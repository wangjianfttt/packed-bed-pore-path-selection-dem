#!/usr/bin/env python3
"""Compare Siahaan-2020 single-orifice LIGGGHTS transit times with experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    """Parse benchmark case and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, help="Generated benchmark case root.")
    parser.add_argument("--config", required=True, help="Siahaan-2020 benchmark JSON.")
    parser.add_argument("--out", required=True, help="Directory for tables and summary JSON.")
    return parser.parse_args()


def read_liggghts_trajectory(path: Path, timestep_s: float) -> pd.DataFrame:
    """Read one-particle LIGGGHTS custom-dump frames into a time series."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    records: list[dict[str, float]] = []
    index = 0
    while index < len(lines):
        if lines[index] != "ITEM: TIMESTEP":
            index += 1
            continue
        step = int(lines[index + 1])
        if lines[index + 2] != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"Malformed dump near line {index + 3}: {path}")
        atom_count = int(lines[index + 3])
        header_index = index + 8
        header = lines[header_index].split()[2:]
        if "z" not in header:
            raise ValueError(f"Dump lacks z coordinate: {path}")
        for row in lines[header_index + 1 : header_index + 1 + atom_count]:
            values = row.split()
            record = {name: float(value) for name, value in zip(header, values)}
            record["step"] = float(step)
            record["time_s"] = step * timestep_s
            records.append(record)
        index = header_index + 1 + atom_count
    if not records:
        raise ValueError(f"No trajectory records found in {path}")
    return pd.DataFrame.from_records(records).sort_values("step").reset_index(drop=True)


def first_downward_crossing_time(frame: pd.DataFrame, plane_z: float) -> float | None:
    """Linearly interpolate the first downward crossing of a horizontal plane."""
    if not {"time_s", "z"}.issubset(frame.columns):
        raise ValueError("Trajectory requires time_s and z columns.")
    for previous, current in zip(frame.iloc[:-1].itertuples(), frame.iloc[1:].itertuples()):
        if previous.z > plane_z >= current.z:
            dz = current.z - previous.z
            if dz == 0.0:
                return float(current.time_s)
            fraction = (plane_z - previous.z) / dz
            return float(previous.time_s + fraction * (current.time_s - previous.time_s))
    return None


def error_metrics(prediction: np.ndarray, observation: np.ndarray) -> dict[str, float]:
    """Return mean-scale and release-position response diagnostics."""
    if prediction.shape != observation.shape or prediction.size == 0:
        raise ValueError("Prediction and observation must be non-empty and equally shaped.")
    residual = prediction - observation
    prediction_centered = prediction - np.mean(prediction)
    observation_centered = observation - np.mean(observation)
    observation_range = float(np.ptp(observation))
    correlation = float(np.corrcoef(prediction, observation)[0, 1]) if prediction.size > 1 else math.nan
    return {
        "mae_s": float(np.mean(np.abs(residual))),
        "rmse_s": float(np.sqrt(np.mean(residual**2))),
        "bias_s": float(np.mean(residual)),
        "centered_rmse_s": float(
            np.sqrt(np.mean((prediction_centered - observation_centered) ** 2))
        ),
        "pearson_r": correlation,
        "predicted_mean_s": float(np.mean(prediction)),
        "observed_mean_s": float(np.mean(observation)),
        "predicted_position_range_s": float(np.ptp(prediction)),
        "observed_position_range_s": observation_range,
        "predicted_to_observed_position_range_ratio": (
            math.nan if observation_range == 0.0 else float(np.ptp(prediction)) / observation_range
        ),
        "mean_relative_error_percent": float(
            100.0 * (np.mean(prediction) - np.mean(observation)) / np.mean(observation)
        ),
    }


def measured_restitution(frame: pd.DataFrame) -> float:
    """Measure restitution from the incoming and rebound axial velocities."""
    if "vz" not in frame.columns:
        raise ValueError("Restitution trajectory requires vz.")
    incoming = float(frame["vz"].min())
    outgoing = float(frame["vz"].max())
    if incoming >= 0.0 or outgoing <= 0.0:
        raise ValueError("Trajectory does not contain both approach and rebound velocities.")
    return outgoing / abs(incoming)


def analyze_cases(cases_root: Path, config_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Extract transit times and summarize each missing-parameter combination."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads((cases_root / "manifest.json").read_text(encoding="utf-8"))
    reported = config["reported"]
    lower_sensor = float(config["numerics"]["lower_sensor_height_m"])
    timestep = float(config["numerics"]["timestep_s"])
    experimental = reported["experimental_transit_time_s"]
    source_dem = reported["source_dem_transit_time_s"]
    rows: list[dict[str, object]] = []
    for case in manifest["cases"]:
        dump_path = cases_root / case["case_id"] / "trajectory.dump"
        if not dump_path.exists():
            rows.append({**case, "status": "missing_dump", "transit_time_s": math.nan})
            continue
        trajectory = read_liggghts_trajectory(dump_path, timestep)
        transit = first_downward_crossing_time(trajectory, lower_sensor)
        label = str(case["release_position"])
        rows.append(
            {
                **case,
                "status": "crossed" if transit is not None else "not_crossed",
                "transit_time_s": transit if transit is not None else math.nan,
                "experimental_time_s": float(experimental[label]),
                "source_dem_time_s": float(source_dem[label]),
            }
        )
    transit_frame = pd.DataFrame(rows)
    summaries: list[dict[str, object]] = []
    complete_groups = 0
    for (density, kt_ratio), group in transit_frame.groupby(["density_kg_per_m3", "kt_over_kn"]):
        valid = group[group["status"] == "crossed"].sort_values("release_position")
        summary: dict[str, object] = {
            "density_kg_per_m3": float(density),
            "kt_over_kn": float(kt_ratio),
            "crossed_positions": int(len(valid)),
        }
        if len(valid) == 6:
            complete_groups += 1
            summary.update(
                error_metrics(
                    valid["transit_time_s"].to_numpy(float),
                    valid["experimental_time_s"].to_numpy(float),
                )
            )
        summaries.append(summary)
    summary_frame = pd.DataFrame(summaries)
    source_positions = sorted(experimental)
    source_metrics = error_metrics(
        np.array([float(source_dem[label]) for label in source_positions]),
        np.array([float(experimental[label]) for label in source_positions]),
    )
    restitution_path = cases_root / str(manifest.get("restitution_check", "_restitution_check")) / "restitution_trajectory.dump"
    restitution_result: dict[str, object] = {"status": "missing"}
    if restitution_path.exists():
        restitution_frame = read_liggghts_trajectory(restitution_path, timestep)
        measured = measured_restitution(restitution_frame)
        target = float(reported["normal_restitution"])
        restitution_result = {
            "status": "complete",
            "target": target,
            "measured": measured,
            "relative_error_percent": 100.0 * (measured - target) / target,
        }
    reference = transit_frame[
        np.isclose(transit_frame["density_kg_per_m3"], 2500.0)
        & np.isclose(transit_frame["kt_over_kn"], 2.0 / 7.0)
        & (transit_frame["status"] == "crossed")
    ].sort_values("release_position")
    reference_metrics = None
    if len(reference) == 6:
        reference_metrics = error_metrics(
            reference["transit_time_s"].to_numpy(float),
            reference["experimental_time_s"].to_numpy(float),
        )
    complete_summary = summary_frame[summary_frame["crossed_positions"] == 6]
    density_ranges: dict[str, float] = {}
    if len(complete_summary):
        for ratio, group in complete_summary.groupby("kt_over_kn"):
            density_ranges[f"kt_over_kn_{ratio:.6g}"] = float(
                group["predicted_mean_s"].max() - group["predicted_mean_s"].min()
            )
    result = {
        "source_doi": config["source"]["doi"],
        "case_count": int(len(transit_frame)),
        "complete_parameter_groups": complete_groups,
        "source_dem_vs_experiment": source_metrics,
        "linear_contact_restitution_check": restitution_result,
        "predefined_reference_group": {
            "density_kg_per_m3": 2500.0,
            "kt_over_kn": 2.0 / 7.0,
            "selection_basis": "Common linear-spring DEM relation selected before comparing transit-time errors; not fitted to the six experimental values.",
            "metrics": reference_metrics,
        },
        "density_sensitivity_predicted_mean_range_s": density_ranges,
        "validation_scope": config["interpretation"]["validation_scope"],
        "unreported_source_parameters": config["interpretation"]["missing_source_values"],
        "status": "complete" if complete_groups == len(summary_frame) else "incomplete",
    }
    return transit_frame, summary_frame, result


def plot_comparison(transit: pd.DataFrame, output_stem: Path) -> None:
    """Plot position-wise agreement and missing-parameter sensitivity."""
    complete = transit[transit["status"] == "crossed"].copy()
    labels = sorted(complete["release_position"].unique())
    x = np.arange(len(labels), dtype=float)
    experiment = complete.groupby("release_position")["experimental_time_s"].first().reindex(labels)
    source_dem = complete.groupby("release_position")["source_dem_time_s"].first().reindex(labels)
    low_kt = complete[np.isclose(complete["kt_over_kn"], 2.0 / 7.0)]
    high_kt = complete[np.isclose(complete["kt_over_kn"], 1.0)]

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    ax = axes[0]
    ax.scatter(
        x - 0.21,
        experiment,
        marker="o",
        s=30,
        facecolor="#2F5597",
        edgecolor="#2F5597",
        label="Experiment",
    )
    ax.scatter(
        x - 0.07,
        source_dem,
        marker="s",
        s=28,
        facecolor="white",
        edgecolor="#5B6573",
        label="Source DEM",
    )
    for offset, subset, marker, label, color, face in (
        (0.07, low_kt, "^", r"Present DEM, $k_t/k_n=2/7$", "#009E73", "#009E73"),
        (0.21, high_kt, "D", r"Present DEM, $k_t/k_n=1$", "#D55E00", "white"),
    ):
        grouped = subset.groupby("release_position")["transit_time_s"].agg(["mean", "min", "max"]).reindex(labels)
        ax.errorbar(
            x + offset,
            grouped["mean"],
            yerr=np.vstack((grouped["mean"] - grouped["min"], grouped["max"] - grouped["mean"])),
            fmt=marker,
            ms=4.8,
            mfc=face,
            mec=color,
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            label=label,
        )
    ax.set_xticks(x, labels)
    ax.set_xlabel("Release position")
    ax.set_ylabel("Transit time (s)")
    ax.set_ylim(0.18, 0.54)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8,
        handletextpad=0.35,
        columnspacing=0.7,
        borderaxespad=0.2,
    )
    ax.text(-0.08, 1.03, "(a)", transform=ax.transAxes, va="top", fontweight="bold", clip_on=False)

    ax = axes[1]
    density_jitter = {2400.0: -0.008, 2500.0: 0.0, 2600.0: 0.008}
    markers = {2400.0: "o", 2500.0: "s", 2600.0: "^"}
    density_colors = {2400.0: "#56B4E9", 2500.0: "#009E73", 2600.0: "#D55E00"}
    ratio_positions = {2.0 / 7.0: 0.0, 1.0: 1.0}
    label_jitter = {label: offset for label, offset in zip(labels, np.linspace(-0.09, 0.09, len(labels)))}
    for density, group in complete.groupby("density_kg_per_m3"):
        plot_x = [
            ratio_positions[min(ratio_positions, key=lambda value: abs(value - float(row.kt_over_kn)))]
            + label_jitter[str(row.release_position)]
            + density_jitter[float(density)]
            for row in group.itertuples()
        ]
        ax.scatter(
            plot_x,
            group["transit_time_s"],
            marker=markers[float(density)],
            s=22,
            facecolor="white",
            edgecolor=density_colors[float(density)],
            linewidth=0.8,
            label=rf"${int(density)}\ \mathrm{{kg\,m^{{-3}}}}$",
        )
    for ratio, group in complete.groupby("kt_over_kn"):
        center = ratio_positions[min(ratio_positions, key=lambda value: abs(value - float(ratio)))]
        ax.scatter([center], [group["transit_time_s"].mean()], marker="_", s=240, linewidth=1.3, color="#2F5597", zorder=4)
    ax.axhline(float(experiment.mean()), color="#2F5597", linestyle="--", linewidth=1.0, label="Experimental mean")
    ax.set_xticks([0.0, 1.0], [r"$2/7$", "1"])
    ax.set_xlim(-0.22, 1.22)
    ax.set_xlabel(r"Tangential-to-normal stiffness ratio, $k_t/k_n$")
    ax.set_ylabel("Transit time (s)")
    ax.set_ylim(0.18, 0.54)
    ax.legend(
        loc="upper right",
        fontsize=8,
        handletextpad=0.35,
        borderaxespad=0.2,
    )
    ax.text(-0.08, 1.03, "(b)", transform=ax.transAxes, va="top", fontweight="bold", clip_on=False)
    for axis in axes:
        axis.grid(False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    for suffix, kwargs in (
        (".pdf", {}),
        (".eps", {"format": "eps"}),
        (".png", {"dpi": 300}),
        (".tiff", {"dpi": 500}),
    ):
        fig.savefig(output_stem.with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> int:
    """Write transit-time tables and summary metrics."""
    args = parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    transit, summary, result = analyze_cases(Path(args.cases), Path(args.config))
    transit.to_csv(output / "siahaan2020_transit_times.csv", index=False)
    summary.to_csv(output / "siahaan2020_parameter_sensitivity.csv", index=False)
    plot_comparison(transit, output / "siahaan2020_single_orifice_validation")
    (output / "siahaan2020_validation_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
