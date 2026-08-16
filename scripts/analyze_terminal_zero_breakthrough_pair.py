#!/usr/bin/env python3
"""Compare in-bed migration in two completed zero-breakthrough DEM cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS_M = np.asarray([0.005, 0.010, 0.015, 0.020, 0.025])
PATH_METRICS = {
    "sampled_tortuosity": "Tortuosity",
    "sampled_backtracking_fraction": "Backtracking",
    "sampled_transverse_to_axial_path": "Transverse/axial path",
    "sampled_bed_proximity_fraction": "Bed proximity",
}


@dataclass(frozen=True)
class CaseData:
    """Validated terminal trajectory data and metadata for one DEM case."""

    label: str
    directory: Path
    audit: dict[str, object]
    time_series: pd.DataFrame
    particles: pd.DataFrame
    fine_diameter_m: float
    gas_velocity_m_s: float
    drag_to_weight: float


def parse_args() -> argparse.Namespace:
    """Parse two terminal result directories and plotting parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-a", required=True)
    parser.add_argument("--case-b", required=True)
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--label-b", required=True)
    parser.add_argument("--fine-diameter-a", type=float, required=True)
    parser.add_argument("--fine-diameter-b", type=float, required=True)
    parser.add_argument("--gas-velocity-a", type=float, required=True)
    parser.add_argument("--gas-velocity-b", type=float, required=True)
    parser.add_argument("--gas-viscosity", type=float, required=True)
    parser.add_argument("--particle-density", type=float, required=True)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--outlet", type=float, default=0.045)
    parser.add_argument("--deep-threshold", type=float, default=0.015)
    parser.add_argument("--cohorts", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stem", default="terminal_zero_breakthrough_pair")
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stokes_drag_to_weight(
    gas_viscosity_pa_s: float,
    gas_velocity_m_s: float,
    particle_density_kg_m3: float,
    fine_diameter_m: float,
    gravity_m_s2: float,
) -> float:
    """Return ``18 mu u/(rho_p g d_f^2)`` for axial Stokes drag."""
    values = np.asarray(
        [
            gas_viscosity_pa_s,
            gas_velocity_m_s,
            particle_density_kg_m3,
            fine_diameter_m,
            gravity_m_s2,
        ],
        dtype=float,
    )
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("Stokes drag-to-weight inputs must be finite and positive")
    return float(
        18.0
        * gas_viscosity_pa_s
        * gas_velocity_m_s
        / (particle_density_kg_m3 * gravity_m_s2 * fine_diameter_m**2)
    )


def load_completed_zero_breakthrough_case(
    directory: Path,
    label: str,
    fine_diameter_m: float,
    gas_velocity_m_s: float,
    gas_viscosity_pa_s: float,
    particle_density_kg_m3: float,
    gravity_m_s2: float,
) -> CaseData:
    """Load and validate one completed, particle-conserving zero-BTC case."""
    directory = directory.resolve()
    required_paths = {
        "audit": directory / "audit.json",
        "time_series": directory / "breakthrough_timeseries.csv",
        "particles": directory / "particle_first_passage.csv",
    }
    missing = [str(path) for path in required_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Terminal case lacks files: {missing}")
    audit = json.loads(required_paths["audit"].read_text(encoding="utf-8"))
    time_series = pd.read_csv(required_paths["time_series"])
    particles = pd.read_csv(required_paths["particles"])
    required_particle_columns = {
        "particle_id",
        "first_observed_step",
        "first_observed_x_m",
        "net_axial_displacement_m",
        *PATH_METRICS,
    }
    missing_columns = required_particle_columns.difference(particles.columns)
    if missing_columns:
        raise ValueError(f"Particle table lacks columns: {sorted(missing_columns)}")
    if particles["particle_id"].duplicated().any():
        raise ValueError("Particle table contains duplicate IDs")
    terminal_checks = {
        "complete": audit.get("status") == "complete",
        "zero_btc": float(audit.get("btc_final", np.nan)) == 0.0,
        "zero_outlet_count": int(audit.get("outlet_count_final", -1)) == 0,
        "particle_accounting": audit.get(
            "open_collector_particle_accounting_passed"
        )
        is True,
        "thermo_conservation": audit.get("thermo_atom_conservation_passed") is True,
        "all_particles_represented": len(particles)
        == int(audit.get("inserted_count_final", -1)),
    }
    if not all(terminal_checks.values()):
        raise ValueError(f"Case is not a valid terminal zero-BTC case: {terminal_checks}")
    particles = particles.copy()
    particles["terminal_x_m"] = pd.to_numeric(
        particles["first_observed_x_m"], errors="raise"
    ) + pd.to_numeric(particles["net_axial_displacement_m"], errors="raise")
    if not np.isfinite(particles["terminal_x_m"]).all():
        raise ValueError("Derived terminal axial positions are nonfinite")
    return CaseData(
        label=label,
        directory=directory,
        audit=audit,
        time_series=time_series,
        particles=particles,
        fine_diameter_m=fine_diameter_m,
        gas_velocity_m_s=gas_velocity_m_s,
        drag_to_weight=stokes_drag_to_weight(
            gas_viscosity_pa_s,
            gas_velocity_m_s,
            particle_density_kg_m3,
            fine_diameter_m,
            gravity_m_s2,
        ),
    )


def validate_case_pair(case_a: CaseData, case_b: CaseData) -> dict[str, object]:
    """Verify the common bed, particle count, times and observation endpoint."""
    ids_a = np.sort(case_a.particles["particle_id"].to_numpy(dtype=np.int64))
    ids_b = np.sort(case_b.particles["particle_id"].to_numpy(dtype=np.int64))
    steps_a = case_a.time_series["timestep"].to_numpy(dtype=np.int64)
    steps_b = case_b.time_series["timestep"].to_numpy(dtype=np.int64)
    bed_sha_a = str(case_a.audit["profile_clean_domain_accepted_bed_data_sha256"])
    bed_sha_b = str(case_b.audit["profile_clean_domain_accepted_bed_data_sha256"])
    checks = {
        "same_bed_sha256": bed_sha_a == bed_sha_b,
        "same_particle_ids": np.array_equal(ids_a, ids_b),
        "same_saved_timesteps": np.array_equal(steps_a, steps_b),
        "same_particle_count": len(ids_a) == len(ids_b),
        "same_terminal_step": int(steps_a[-1]) == int(steps_b[-1]),
    }
    if not all(checks.values()):
        raise ValueError(f"Terminal cases are not comparable: {checks}")
    return {
        **checks,
        "bed_data_sha256": bed_sha_a,
        "particle_count": int(len(ids_a)),
        "frame_count": int(len(steps_a)),
        "terminal_step": int(steps_a[-1]),
        "particle_id_sha256": hashlib.sha256(
            ids_a.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "scope": (
            "Same bed, release seed and saved times; particle-level initial "
            "coordinates differ after changing fine-particle diameter, so "
            "comparisons are distributional rather than paired-ID inference."
        ),
    }


def axial_survival(
    terminal_x_m: np.ndarray, positions_m: np.ndarray
) -> np.ndarray:
    """Return the fraction of particles at or beyond each axial position."""
    values = np.asarray(terminal_x_m, dtype=float)
    positions = np.asarray(positions_m, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Terminal positions must be a nonempty finite array")
    if not len(positions) or not np.isfinite(positions).all():
        raise ValueError("Evaluation positions must be a nonempty finite array")
    return np.asarray(
        [(values >= position - 1.0e-12).mean() for position in positions]
    )


def stage_survival_table(
    case: CaseData, thresholds_m: np.ndarray
) -> pd.DataFrame:
    """Build cumulative and conditional passage fractions across axial stages."""
    thresholds = np.asarray(thresholds_m, dtype=float)
    if np.any(np.diff(thresholds) <= 0.0) or np.any(thresholds <= 0.0):
        raise ValueError("Axial thresholds must be positive and strictly increasing")
    cumulative = axial_survival(
        case.particles["terminal_x_m"].to_numpy(dtype=float), thresholds
    )
    conditional = np.full(len(thresholds), np.nan)
    conditional[0] = cumulative[0]
    for index in range(1, len(thresholds)):
        conditional[index] = (
            np.nan
            if cumulative[index - 1] == 0.0
            else cumulative[index] / cumulative[index - 1]
        )
    return pd.DataFrame(
        {
            "case": case.label,
            "threshold_m": thresholds,
            "threshold_mm": thresholds * 1000.0,
            "particle_count_at_or_beyond": np.rint(
                cumulative * len(case.particles)
            ).astype(int),
            "cumulative_fraction": cumulative,
            "conditional_fraction_from_previous_stage": conditional,
        }
    )


def injection_cohort_table(
    case: CaseData, thresholds_m: np.ndarray, cohort_count: int
) -> pd.DataFrame:
    """Summarize depth fractions across equal-count release-time cohorts."""
    if cohort_count < 2 or cohort_count > len(case.particles):
        raise ValueError("cohort_count must be between 2 and the particle count")
    frame = case.particles.sort_values(
        ["first_observed_step", "particle_id"]
    ).copy()
    frame["release_cohort"] = np.floor(
        np.arange(len(frame), dtype=float) * cohort_count / len(frame)
    ).astype(int)
    rows: list[dict[str, object]] = []
    for cohort, group in frame.groupby("release_cohort", sort=True):
        for threshold in np.asarray(thresholds_m, dtype=float):
            rows.append(
                {
                    "case": case.label,
                    "release_cohort": int(cohort),
                    "particle_count": int(len(group)),
                    "threshold_m": float(threshold),
                    "threshold_mm": float(threshold * 1000.0),
                    "fraction_at_or_beyond": float(
                        (
                            group["terminal_x_m"]
                            >= threshold - 1.0e-12
                        ).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def deep_pathway_table(case: CaseData, deep_threshold_m: float) -> pd.DataFrame:
    """Compare path descriptors above and below a selected penetration depth."""
    if not np.isfinite(deep_threshold_m) or deep_threshold_m <= 0.0:
        raise ValueError("deep_threshold_m must be finite and positive")
    deep = case.particles["terminal_x_m"] >= deep_threshold_m - 1.0e-12
    if not deep.any() or deep.all():
        raise ValueError("Deep threshold must split the particle population")
    rows: list[dict[str, object]] = []
    for metric, label in PATH_METRICS.items():
        shallow_values = pd.to_numeric(
            case.particles.loc[~deep, metric], errors="coerce"
        )
        deep_values = pd.to_numeric(case.particles.loc[deep, metric], errors="coerce")
        shallow_median = float(shallow_values.median())
        deep_median = float(deep_values.median())
        rows.append(
            {
                "case": case.label,
                "metric": metric,
                "metric_label": label,
                "deep_threshold_m": deep_threshold_m,
                "deep_particle_count": int(deep.sum()),
                "shallow_particle_count": int((~deep).sum()),
                "deep_median": deep_median,
                "shallow_median": shallow_median,
                "deep_to_shallow_median_ratio": (
                    None if shallow_median == 0.0 else deep_median / shallow_median
                ),
            }
        )
    return pd.DataFrame(rows)


def case_summary(case: CaseData, outlet_m: float) -> dict[str, object]:
    """Return manuscript-facing terminal descriptors for one completed case."""
    terminal_x = case.particles["terminal_x_m"]
    return {
        "label": case.label,
        "run_id": case.audit["run_id"],
        "fine_diameter_m": case.fine_diameter_m,
        "gas_velocity_m_s": case.gas_velocity_m_s,
        "stokes_drag_to_weight": case.drag_to_weight,
        "particle_count": int(len(case.particles)),
        "terminal_time_s": float(case.time_series.iloc[-1]["time_s"]),
        "outlet_m": outlet_m,
        "btc_final": float(case.audit["btc_final"]),
        "retention_final": float(case.audit["retention_final"]),
        "mean_terminal_x_m": float(terminal_x.mean()),
        "median_terminal_x_m": float(terminal_x.median()),
        "x90_terminal_m": float(terminal_x.quantile(0.90)),
        "x99_terminal_m": float(terminal_x.quantile(0.99)),
        "maximum_terminal_x_m": float(terminal_x.max()),
    }


def configure_style() -> None:
    """Apply a color-first, print-readable Powder Technology plot style."""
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
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "lines.linewidth": 1.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_pair(
    cases: tuple[CaseData, CaseData],
    stage_table: pd.DataFrame,
    cohort_table: pd.DataFrame,
    pathway_table: pd.DataFrame,
    outlet_m: float,
    out_dir: Path,
    stem: str,
) -> None:
    """Create a four-panel mechanism figure for the terminal pair."""
    configure_style()
    colors = ("#007C83", "#D55E00")
    light_colors = ("#D9ECEE", "#F6E2D3")
    linestyles = ("-", "--")
    markers = ("o", "s")
    short_labels = tuple(
        rf"$F_d/W={case.drag_to_weight:.1f}$" for case in cases
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25))

    axis = axes[0, 0]
    for case, color, linestyle in zip(cases, colors, linestyles):
        time = case.time_series["time_s"].to_numpy(dtype=float) * 1000.0
        axis.plot(
            time,
            case.time_series["mean_x_m"] * 1000.0,
            color=color,
            linestyle=linestyle,
        )
        axis.plot(
            time,
            case.time_series["x99_m"] * 1000.0,
            color=color,
            linestyle=":",
            linewidth=1.0,
        )
    axis.axhline(
        outlet_m * 1000.0,
        color="#4D4D4D",
        linestyle="-.",
        linewidth=0.9,
    )
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Axial position (mm)")
    axis.set_xlim(left=0.0)
    axis.set_ylim(bottom=0.0)
    case_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=linestyle,
            label=label,
        )
        for color, linestyle, label in zip(colors, linestyles, short_labels)
    ]
    style_handles = [
        Line2D([0], [0], color="#555555", linestyle="-", label="mean"),
        Line2D(
            [0], [0], color="#555555", linestyle=":", label="99th percentile"
        ),
        Line2D([0], [0], color="#555555", linestyle="-.", label="outlet"),
    ]
    legend_cases = axis.legend(
        handles=case_handles,
        frameon=False,
        fontsize=8,
        loc="upper left",
    )
    axis.add_artist(legend_cases)
    axis.legend(
        handles=style_handles,
        frameon=False,
        fontsize=8,
        loc="upper right",
    )

    axis = axes[0, 1]
    evaluation_m = np.linspace(0.0, outlet_m, 361)
    for case, color, linestyle, short_label in zip(
        cases, colors, linestyles, short_labels
    ):
        survival = axial_survival(
            case.particles["terminal_x_m"].to_numpy(dtype=float), evaluation_m
        )
        positive = survival > 0.0
        axis.semilogy(
            evaluation_m[positive] * 1000.0,
            survival[positive],
            color=color,
            linestyle=linestyle,
            label=short_label,
        )
    axis.axvline(
        outlet_m * 1000.0, color="#4D4D4D", linestyle="-.", linewidth=0.9
    )
    axis.set_xlabel("Axial position (mm)")
    axis.set_ylabel("Fraction at or beyond position")
    axis.set_xlim(0.0, outlet_m * 1000.0)
    axis.set_ylim(1.0 / len(cases[0].particles), 1.05)
    axis.legend(frameon=False, fontsize=8, loc="upper right")

    axis = axes[1, 0]
    for case, color, light_color, marker, linestyle, short_label in zip(
        cases, colors, light_colors, markers, linestyles, short_labels
    ):
        subset = stage_table.loc[stage_table["case"].eq(case.label)]
        grouped = cohort_table.loc[cohort_table["case"].eq(case.label)].groupby(
            "threshold_mm"
        )["fraction_at_or_beyond"]
        lower = grouped.min().reindex(subset["threshold_mm"]).to_numpy()
        upper = grouped.max().reindex(subset["threshold_mm"]).to_numpy()
        center = subset["cumulative_fraction"].to_numpy()
        axis.fill_between(
            subset["threshold_mm"],
            np.where(lower > 0.0, lower, np.nan),
            np.where(upper > 0.0, upper, np.nan),
            color=light_color,
            linewidth=0.0,
        )
        axis.semilogy(
            subset["threshold_mm"],
            np.where(center > 0.0, center, np.nan),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markersize=4.5,
            label=short_label,
        )
    axis.set_xlabel("Penetration threshold (mm)")
    axis.set_ylabel("Cumulative fraction")
    axis.set_xticks(stage_table["threshold_mm"].drop_duplicates())
    axis.set_ylim(1.0 / len(cases[0].particles), 1.05)
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        title="line: all particles\nband: 10 release-time cohorts",
        title_fontsize=8,
    )

    axis = axes[1, 1]
    metric_order = list(PATH_METRICS)
    x = np.arange(len(metric_order), dtype=float)
    width = 0.32
    for case_index, (case, color, marker, short_label) in enumerate(
        zip(cases, colors, markers, short_labels)
    ):
        subset = pathway_table.loc[pathway_table["case"].eq(case.label)].set_index(
            "metric"
        )
        ratios = pd.to_numeric(
            subset.loc[metric_order, "deep_to_shallow_median_ratio"],
            errors="coerce",
        ).to_numpy()
        positions = x + (case_index - 0.5) * width
        axis.scatter(
            positions,
            ratios,
            color=color,
            marker=marker,
            s=28,
            edgecolor="white",
            linewidth=0.5,
            label=short_label,
            zorder=3,
        )
        for position, ratio in zip(positions, ratios):
            axis.vlines(position, 0.0, ratio, color=color, linewidth=1.0)
    axis.axhline(1.0, color="#4D4D4D", linestyle="--", linewidth=0.8)
    axis.set_xticks(
        x,
        [PATH_METRICS[key] for key in metric_order],
        rotation=14,
        ha="right",
    )
    axis.set_ylabel("Deep/shallow median ratio")
    axis.set_ylim(0.0, 1.15)
    axis.legend(frameon=False, fontsize=8, loc="lower right")

    for panel_index, axis in enumerate(axes.flat):
        axis.text(
            0.0,
            1.02,
            f"({chr(ord('a') + panel_index)})",
            transform=axis.transAxes,
            fontweight="bold",
            fontsize=8.5,
        )
        axis.tick_params(which="both", direction="in")

    fig.tight_layout(w_pad=1.15, h_pad=1.15)
    base = out_dir / stem
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    fig.savefig(base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def strict_json(value: object) -> object:
    """Convert NumPy values and nonfinite floats into strict JSON values."""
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
    """Analyze two completed cases and write tables, metadata and figures."""
    args = parse_args()
    if args.outlet <= 0.0:
        raise ValueError("outlet must be positive")
    cases = (
        load_completed_zero_breakthrough_case(
            Path(args.case_a),
            args.label_a,
            args.fine_diameter_a,
            args.gas_velocity_a,
            args.gas_viscosity,
            args.particle_density,
            args.gravity,
        ),
        load_completed_zero_breakthrough_case(
            Path(args.case_b),
            args.label_b,
            args.fine_diameter_b,
            args.gas_velocity_b,
            args.gas_viscosity,
            args.particle_density,
            args.gravity,
        ),
    )
    comparability = validate_case_pair(*cases)
    stage = pd.concat(
        [stage_survival_table(case, DEFAULT_THRESHOLDS_M) for case in cases],
        ignore_index=True,
    )
    cohorts = pd.concat(
        [
            injection_cohort_table(case, DEFAULT_THRESHOLDS_M, args.cohorts)
            for case in cases
        ],
        ignore_index=True,
    )
    pathways = pd.concat(
        [deep_pathway_table(case, args.deep_threshold) for case in cases],
        ignore_index=True,
    )
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage.to_csv(out_dir / f"{args.stem}_stage_survival.csv", index=False)
    cohorts.to_csv(out_dir / f"{args.stem}_release_cohorts.csv", index=False)
    pathways.to_csv(out_dir / f"{args.stem}_pathway_metrics.csv", index=False)
    plot_pair(
        cases,
        stage,
        cohorts,
        pathways,
        args.outlet,
        out_dir,
        args.stem,
    )
    inputs: dict[str, str] = {}
    for case in cases:
        for name in (
            "audit.json",
            "breakthrough_timeseries.csv",
            "particle_first_passage.csv",
        ):
            path = case.directory / name
            inputs[str(path)] = sha256(path)
    output_names = (
        f"{args.stem}_stage_survival.csv",
        f"{args.stem}_release_cohorts.csv",
        f"{args.stem}_pathway_metrics.csv",
        f"{args.stem}.pdf",
        f"{args.stem}.eps",
        f"{args.stem}.tiff",
        f"{args.stem}.png",
    )
    outputs = {
        str(out_dir / name): sha256(out_dir / name)
        for name in output_names
    }
    payload = {
        "status": "complete_terminal_pair",
        "comparability": comparability,
        "cases": [case_summary(case, args.outlet) for case in cases],
        "stage_survival": stage.to_dict(orient="records"),
        "deep_pathway_metrics": pathways.to_dict(orient="records"),
        "input_sha256": inputs,
        "output_sha256": outputs,
        "interpretation_scope": (
            "Two completed conditions from one bed and one release realization. "
            "Values describe terminal in-bed migration and serial depth selection; "
            "they do not establish the complete size-velocity response or "
            "between-realization uncertainty."
        ),
    }
    (out_dir / f"{args.stem}_summary.json").write_text(
        json.dumps(strict_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
