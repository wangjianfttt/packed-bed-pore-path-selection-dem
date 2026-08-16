#!/usr/bin/env python3
"""Relate supplied fine-particle loading to bed occupancy and structural loss."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REQUIRED_MANIFEST = {
    "label", "series_csv", "summary_json", "df_over_dp", "intended_count",
    "trajectory_status", "expected_final_step",
}
REQUIRED_SERIES = {
    "timestep",
    "time_s",
    "solver_completion_fraction",
    "fine_particles_in_frame",
    "fine_centres_upstream",
    "fine_centres_in_packed_section",
    "max_local_porosity_loss",
    "mean_local_porosity_loss",
    "connectivity_loss",
    "kozeny_carman_resistance_increase",
}


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one pathway source artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source_path(project_root: Path, value: object) -> Path:
    """Resolve one manifest path relative to the configured project root."""
    path = Path(str(value))
    return path if path.is_absolute() else project_root / path


def assemble_pathway_table(
    manifest: pd.DataFrame,
    project_root: Path,
    bed_particle_count: int,
) -> pd.DataFrame:
    """Combine time-resolved CT tables and derive loading coordinates."""
    missing = REQUIRED_MANIFEST - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest lacks required columns: {sorted(missing)}")
    if bed_particle_count <= 0:
        raise ValueError("Bed-particle count must be positive")

    frames: list[pd.DataFrame] = []
    for record in manifest.to_dict(orient="records"):
        status = str(record["trajectory_status"]).strip().lower()
        if status != "complete":
            raise ValueError(
                f"Pathway synthesis requires terminal trajectories; "
                f"{record['label']} is {status!r}"
            )
        path = resolve_source_path(project_root, record["series_csv"])
        summary_path = resolve_source_path(project_root, record["summary_json"])
        if not path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(
                f"Pathway source is missing for {record['label']}: "
                f"{path} or {summary_path}"
            )
        series = pd.read_csv(path)
        missing_series = REQUIRED_SERIES - set(series.columns)
        if missing_series:
            raise ValueError(f"{path} lacks columns: {sorted(missing_series)}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_final_step = int(record["expected_final_step"])
        if summary.get("status") != "complete_trajectory":
            raise ValueError(
                f"Pathway summary is not terminal for {record['label']}: "
                f"{summary.get('status')!r}"
            )
        timesteps = pd.to_numeric(series["timestep"], errors="coerce").to_numpy(
            dtype=float
        )
        completion = pd.to_numeric(
            series["solver_completion_fraction"], errors="coerce"
        ).to_numpy(dtype=float)
        if (
            series.empty
            or not np.isfinite(timesteps).all()
            or not np.isfinite(completion).all()
            or np.any(np.diff(timesteps) <= 0.0)
            or int(timesteps[-1]) != expected_final_step
            or completion[-1] < 1.0 - 1.0e-12
        ):
            raise ValueError(
                f"Pathway series does not close at step {expected_final_step}: {path}"
            )
        latest = summary.get("latest", {})
        if (
            int(latest.get("timestep", -1)) != expected_final_step
            or float(latest.get("solver_completion_fraction", -1.0)) < 1.0 - 1.0e-12
        ):
            raise ValueError(
                f"Pathway summary endpoint does not match {expected_final_step}: "
                f"{summary_path}"
            )
        df_over_dp = float(record["df_over_dp"])
        fine_to_bed_particle_volume = df_over_dp**3
        series = series.copy()
        series["label"] = str(record["label"])
        series["df_over_dp"] = df_over_dp
        series["intended_count"] = int(record["intended_count"])
        series["bed_particle_count"] = bed_particle_count
        series["trajectory_status"] = status
        series["expected_final_step"] = expected_final_step
        series["source_series_path"] = str(path.resolve())
        series["source_series_sha256"] = file_sha256(path)
        series["source_summary_path"] = str(summary_path.resolve())
        series["source_summary_sha256"] = file_sha256(summary_path)
        series["intended_fine_to_bed_solid_volume_ratio"] = (
            int(record["intended_count"])
            * fine_to_bed_particle_volume
            / bed_particle_count
        )
        series["observed_inventory_to_bed_solid_volume_ratio"] = (
            series["fine_particles_in_frame"]
            * fine_to_bed_particle_volume
            / bed_particle_count
        )
        series["in_bed_centres_to_bed_solid_volume_ratio"] = (
            series["fine_centres_in_packed_section"]
            * fine_to_bed_particle_volume
            / bed_particle_count
        )
        supplied = series["fine_particles_in_frame"].to_numpy(dtype=float)
        upstream = series["fine_centres_upstream"].to_numpy(dtype=float)
        in_bed = series["fine_centres_in_packed_section"].to_numpy(dtype=float)
        series["upstream_fraction"] = np.divide(
            upstream, supplied, out=np.full_like(upstream, np.nan), where=supplied > 0
        )
        series["centre_based_bed_entry_fraction"] = np.divide(
            in_bed, supplied, out=np.full_like(in_bed, np.nan), where=supplied > 0
        )
        mean_loss = series["mean_local_porosity_loss"].to_numpy(dtype=float)
        max_loss = series["max_local_porosity_loss"].to_numpy(dtype=float)
        series["localization_factor"] = np.divide(
            max_loss, mean_loss, out=np.full_like(max_loss, np.nan), where=mean_loss > 0
        )
        frames.append(series)
    return pd.concat(frames, ignore_index=True)


def finite_spearman(table: pd.DataFrame, x: str, y: str) -> dict[str, float | int | None]:
    """Return a descriptive Spearman correlation for finite nonzero rows."""
    values = table[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    values = values.loc[(values[x] > 0.0) & (values[y] >= 0.0)]
    if len(values) < 3 or values[x].nunique() < 2 or values[y].nunique() < 2:
        return {"n": int(len(values)), "rho": None}
    result = spearmanr(values[x], values[y])
    return {"n": int(len(values)), "rho": float(result.statistic)}


def summarize_pathways(table: pd.DataFrame) -> dict[str, object]:
    """Summarize final states and descriptive loading-response associations."""
    final = (
        table.sort_values(["label", "timestep"])
        .groupby("label", as_index=False)
        .tail(1)
        .sort_values("df_over_dp")
    )
    columns = [
        "label", "df_over_dp", "intended_count", "bed_particle_count",
        "trajectory_status", "time_s",
        "fine_particles_in_frame", "fine_centres_upstream",
        "fine_centres_in_packed_section",
        "intended_fine_to_bed_solid_volume_ratio",
        "observed_inventory_to_bed_solid_volume_ratio",
        "in_bed_centres_to_bed_solid_volume_ratio",
        "upstream_fraction", "centre_based_bed_entry_fraction",
        "mean_local_porosity_loss", "max_local_porosity_loss",
        "localization_factor", "connectivity_loss",
        "kozeny_carman_resistance_increase",
    ]
    return {
        "loading_definition": (
            "Phi_inventory(t)=N_in_domain(t)*(df/dp)^3/N_b; "
            "Phi_intended=N_intended*(df/dp)^3/N_b; centre-based in-bed "
            "inventory uses N_in_bed(t) in the same expression."
        ),
        "bed_particle_count": int(table["bed_particle_count"].iloc[0]),
        "scope": (
            "Time-resolved numerical-CT geometry. Running trajectories are "
            "intermediate states; hydraulic resistance is porosity-derived. "
            "Pooled time points are not independent replicates, so rank "
            "correlations are descriptive and no significance test is used."
        ),
        "source_artifacts": (
            table[
                [
                    "label",
                    "expected_final_step",
                    "source_series_path",
                    "source_series_sha256",
                    "source_summary_path",
                    "source_summary_sha256",
                ]
            ]
            .drop_duplicates()
            .sort_values("label")
            .to_dict(orient="records")
        ),
        "final_states": final[columns].replace({np.nan: None}).to_dict(orient="records"),
        "associations": {
            "observed_inventory_ratio_vs_mean_porosity_loss": finite_spearman(
                table,
                "observed_inventory_to_bed_solid_volume_ratio",
                "mean_local_porosity_loss",
            ),
            "mean_porosity_loss_vs_connectivity_loss": finite_spearman(
                table, "mean_local_porosity_loss", "connectivity_loss"
            ),
            "mean_porosity_loss_vs_resistance_increase": finite_spearman(
                table, "mean_local_porosity_loss", "kozeny_carman_resistance_increase"
            ),
        },
    }


def plot_pathways(table: pd.DataFrame, output_base: Path) -> None:
    """Plot supplied loading, local accumulation, connectivity and resistance."""
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.linewidth": 0.75,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.75, "ytick.major.width": 0.75,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.1, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D", "v", "P"]
    colors = ["#2F5597", "#009E73", "#D55E00", "#E69F00", "#56B4E9", "#7A5195"]
    for index, (label, group) in enumerate(table.groupby("label", sort=False)):
        group = group.sort_values("timestep")
        df_over_dp = float(group["df_over_dp"].iloc[0])
        intended_count = int(group["intended_count"].iloc[0])
        status = str(group["trajectory_status"].iloc[0])
        common = dict(
            color=colors[index % len(colors)],
            linestyle=styles[index % len(styles)], marker=markers[index % len(markers)],
            markerfacecolor=("white" if status == "running" else None),
            markersize=3.5, linewidth=1.1,
            label=rf"$d_f/d_p={df_over_dp:.2f}$; $N_f={intended_count}$",
        )
        axes[0, 0].plot(
            100 * group["observed_inventory_to_bed_solid_volume_ratio"],
            100 * group["mean_local_porosity_loss"],
            **common,
        )
        axes[0, 1].plot(100 * group["mean_local_porosity_loss"], 100 * group["max_local_porosity_loss"], **common)
        axes[1, 0].plot(100 * group["mean_local_porosity_loss"], 100 * group["connectivity_loss"], **common)
        axes[1, 1].plot(
            100 * group["mean_local_porosity_loss"],
            100 * group["kozeny_carman_resistance_increase"], **common,
        )
    labels = [
        ("Observed fine-solid inventory / bed solid volume (%)", "Mean porosity loss (%)"),
        ("Mean porosity loss (%)", "Maximum local porosity loss (%)"),
        ("Mean porosity loss (%)", "Connected-void loss (%)"),
        (
            "Mean porosity loss (%)",
            "Axial-porosity-only resistance estimate (%)",
        ),
    ]
    for index, (axis, (xlabel, ylabel)) in enumerate(zip(axes.flat, labels)):
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.tick_params(width=0.75)
        for spine in axis.spines.values():
            spine.set_linewidth(0.75)
        axis.text(0.02, 0.96, f"({chr(97 + index)})", transform=axis.transAxes,
                  va="top", fontweight="bold")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, frameon=False, fontsize=8, ncol=3,
        loc="upper center", bbox_to_anchor=(0.5, 1.035),
    )
    for suffix, kwargs in ((".pdf", {}), (".eps", {"format": "eps"}),
                           (".tiff", {"dpi": 500}), (".png", {"dpi": 220})):
        fig.savefig(output_base.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse the pathway manifest and geometric scale parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--bed-particle-count", type=int, default=10000)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Write numerical evidence only; defer the formal figure to R.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the screening-to-clogging pathway analysis."""
    args = parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    table = assemble_pathway_table(
        manifest,
        Path(args.project_root),
        args.bed_particle_count,
    )
    table.to_csv(output / "screening_clogging_pathway.csv", index=False)
    summary = summarize_pathways(table)
    (output / "screening_clogging_pathway_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if not args.no_plot:
        plot_pathways(table, output / "screening_clogging_pathway")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
