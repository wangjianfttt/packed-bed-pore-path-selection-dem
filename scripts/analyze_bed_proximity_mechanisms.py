#!/usr/bin/env python3
"""Quantify in-bed fine-particle proximity, reversal, and penetration depth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import (  # noqa: E402
    load_bed_state,
    read_type2_frame,
    sorted_dump_paths,
)


COMMON_ENTRY_AGE_S = 0.005


def parse_case_spec(value: str) -> tuple[str, Path, float, float]:
    """Parse ``run_id=case_dir@dt_s@df_over_dp`` from the command line."""
    if "=" not in value:
        raise ValueError("case must use run_id=case_dir@dt_s@df_over_dp")
    run_id, payload = value.split("=", 1)
    fields = payload.rsplit("@", 2)
    if len(fields) != 3:
        raise ValueError("case must include @dt_s@df_over_dp")
    case_dir, dt_s, size_ratio = Path(fields[0]).resolve(), float(fields[1]), float(fields[2])
    if not run_id.strip() or dt_s <= 0.0 or size_ratio <= 0.0:
        raise ValueError("run_id, dt_s, and df_over_dp must be positive/nonempty")
    return run_id.strip(), case_dir, dt_s, size_ratio


def nearest_surface_clearance(
    positions: np.ndarray,
    fine_radii: np.ndarray,
    bed_tree: cKDTree,
    bed_radii: np.ndarray,
) -> np.ndarray:
    """Return nearest bed-particle surface clearance for each fine particle."""
    if len(positions) != len(fine_radii):
        raise ValueError("positions and fine_radii must have equal length")
    if len(bed_radii) == 0:
        raise ValueError("bed_radii must not be empty")
    k = min(8, len(bed_radii))
    distances, neighbours = bed_tree.query(positions, k=k)
    distances = np.asarray(distances, dtype=float)
    neighbours = np.asarray(neighbours, dtype=int)
    if k == 1:
        distances = distances[:, None]
        neighbours = neighbours[:, None]
    return np.min(
        distances - (fine_radii[:, None] + bed_radii[neighbours]), axis=1
    )


def analyze_case(
    case_dir: Path,
    dt_s: float,
    bed_length_m: float = 0.045,
    common_entry_age_s: float = COMMON_ENTRY_AGE_S,
    analysis_end_time_s: float | None = None,
) -> pd.DataFrame:
    """Return particle-level saved-frame metrics after first bed entry.

    Clearance and path quantities are evaluated only while a particle centre
    lies inside the packed section. They are lower-bound sampled diagnostics;
    contacts and path curvature between output frames are not reconstructed.
    """
    if dt_s <= 0.0 or bed_length_m <= 0.0 or common_entry_age_s <= 0.0:
        raise ValueError("dt_s, bed_length_m, and common_entry_age_s must be positive")
    if analysis_end_time_s is not None and analysis_end_time_s < 0.0:
        raise ValueError("analysis_end_time_s must be nonnegative")
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 dumps found in {case_dir}")
    bed = load_bed_state(case_dir)
    tree = cKDTree(bed.centers)
    first_step = read_type2_frame(paths[0]).timestep
    state: dict[int, dict[str, object]] = {}

    for path in paths:
        frame = read_type2_frame(path)
        time_s = (frame.timestep - first_step) * dt_s
        if analysis_end_time_s is not None and time_s > analysis_end_time_s + 1.0e-12:
            break
        positions = np.column_stack((frame.x, frame.y, frame.z))
        in_bed = (
            np.isfinite(positions).all(axis=1)
            & (frame.x >= 0.0)
            & (frame.x < bed_length_m)
        )
        clearances = np.full(len(frame.ids), np.nan)
        if np.any(in_bed):
            clearances[in_bed] = nearest_surface_clearance(
                positions[in_bed], frame.radii[in_bed], tree, bed.radii
            )
        current_ids = {int(value) for value in frame.ids}
        for index, raw_id in enumerate(frame.ids):
            particle_id = int(raw_id)
            record = state.setdefault(
                particle_id,
                {
                    "particle_id": particle_id,
                    "fine_radius_m": float(frame.radii[index]),
                    "first_entry_time_s": np.nan,
                    "last_inbed_position": None,
                    "inbed_samples": 0,
                    "overlap_samples": 0,
                    "proximity_samples": 0,
                    "minimum_clearance_m": np.inf,
                    "common_age_samples": 0,
                    "common_age_overlap_samples": 0,
                    "common_age_proximity_samples": 0,
                    "common_age_minimum_clearance_m": np.inf,
                    "sampled_path_m": 0.0,
                    "sampled_axial_path_m": 0.0,
                    "sampled_backward_path_m": 0.0,
                    "sampled_transverse_path_m": 0.0,
                    "maximum_x_m": float(frame.x[index]),
                    "returned_upstream_after_entry": False,
                    "crossed_outlet": False,
                    "final_x_m": float(frame.x[index]),
                },
            )
            record["maximum_x_m"] = max(float(record["maximum_x_m"]), float(frame.x[index]))
            record["final_x_m"] = float(frame.x[index])
            entered = np.isfinite(float(record["first_entry_time_s"]))
            if in_bed[index] and not entered:
                record["first_entry_time_s"] = time_s
                entered = True
            if entered and frame.x[index] < 0.0:
                record["returned_upstream_after_entry"] = True
            if frame.x[index] >= bed_length_m:
                record["crossed_outlet"] = True
            if not in_bed[index]:
                record["last_inbed_position"] = None
                continue

            clearance = float(clearances[index])
            radius = float(frame.radii[index])
            record["inbed_samples"] = int(record["inbed_samples"]) + 1
            record["overlap_samples"] = int(record["overlap_samples"]) + int(clearance <= 0.0)
            record["proximity_samples"] = int(record["proximity_samples"]) + int(clearance <= radius)
            record["minimum_clearance_m"] = min(float(record["minimum_clearance_m"]), clearance)
            entry_age = time_s - float(record["first_entry_time_s"])
            if entry_age <= common_entry_age_s + 1.0e-15:
                record["common_age_samples"] = int(record["common_age_samples"]) + 1
                record["common_age_overlap_samples"] = int(record["common_age_overlap_samples"]) + int(clearance <= 0.0)
                record["common_age_proximity_samples"] = int(record["common_age_proximity_samples"]) + int(clearance <= radius)
                record["common_age_minimum_clearance_m"] = min(
                    float(record["common_age_minimum_clearance_m"]), clearance
                )
            prior = record["last_inbed_position"]
            if prior is not None:
                displacement = positions[index] - np.asarray(prior, dtype=float)
                record["sampled_path_m"] = float(record["sampled_path_m"]) + float(np.linalg.norm(displacement))
                record["sampled_axial_path_m"] = float(record["sampled_axial_path_m"]) + abs(float(displacement[0]))
                record["sampled_backward_path_m"] = float(record["sampled_backward_path_m"]) + max(0.0, -float(displacement[0]))
                record["sampled_transverse_path_m"] = float(record["sampled_transverse_path_m"]) + float(np.linalg.norm(displacement[1:]))
            record["last_inbed_position"] = positions[index].copy()

        for particle_id, record in state.items():
            if particle_id not in current_ids and float(record["maximum_x_m"]) >= bed_length_m:
                record["crossed_outlet"] = True

    rows: list[dict[str, object]] = []
    for record in state.values():
        samples = int(record["inbed_samples"])
        common_samples = int(record["common_age_samples"])
        radius = float(record["fine_radius_m"])
        axial_path = float(record["sampled_axial_path_m"])
        final_x = float(record["final_x_m"])
        rows.append(
            {
                "particle_id": int(record["particle_id"]),
                "entered_bed": samples > 0,
                "first_entry_time_s": float(record["first_entry_time_s"]),
                "returned_upstream_after_entry": bool(record["returned_upstream_after_entry"]),
                "crossed_outlet": bool(record["crossed_outlet"]),
                "final_state": "downstream" if final_x >= bed_length_m else ("in_bed" if final_x >= 0.0 else "upstream"),
                "maximum_x_m": float(record["maximum_x_m"]),
                "inbed_saved_samples": samples,
                "sampled_bed_overlap_fraction": np.nan if samples == 0 else int(record["overlap_samples"]) / samples,
                "sampled_bed_proximity_fraction": np.nan if samples == 0 else int(record["proximity_samples"]) / samples,
                "minimum_sampled_clearance_over_df": np.nan if samples == 0 else float(record["minimum_clearance_m"]) / (2.0 * radius),
                "common_age_saved_samples": common_samples,
                "common_age_overlap_fraction": np.nan if common_samples == 0 else int(record["common_age_overlap_samples"]) / common_samples,
                "common_age_proximity_fraction": np.nan if common_samples == 0 else int(record["common_age_proximity_samples"]) / common_samples,
                "common_age_minimum_clearance_over_df": np.nan if common_samples == 0 else float(record["common_age_minimum_clearance_m"]) / (2.0 * radius),
                "sampled_inbed_path_m": float(record["sampled_path_m"]),
                "sampled_inbed_backtracking_fraction": np.nan if axial_path <= 0.0 else float(record["sampled_backward_path_m"]) / axial_path,
                "sampled_inbed_transverse_to_axial_path": np.nan if axial_path <= 0.0 else float(record["sampled_transverse_path_m"]) / axial_path,
            }
        )
    return pd.DataFrame(rows).sort_values("particle_id").reset_index(drop=True)


def summarize_particles(particles: pd.DataFrame) -> dict[str, object]:
    """Summarize entered-particle proximity without treating particles as runs."""
    entered = particles[particles["entered_bed"]].copy()
    if entered.empty:
        return {
            "supplied_count": len(particles),
            "entered_count": 0,
            "entered_fraction": 0.0,
            "returned_upstream_count": 0,
            "returned_upstream_fraction_of_entered": None,
            "final_in_bed_count": int((particles["final_state"] == "in_bed").sum()),
            "crossed_outlet_count": int(particles["crossed_outlet"].sum()),
            "median_maximum_penetration_mm": None,
            "median_common_age_proximity_fraction": None,
            "median_common_age_overlap_fraction": None,
            "median_common_age_minimum_clearance_over_df": None,
            "median_inbed_backtracking_fraction": None,
            "median_inbed_transverse_to_axial_path": None,
            "maximum_penetration_vs_common_age_proximity_spearman_rho": None,
            "interpretation_scope": (
                "No particle centre entered the packed section within the saved "
                "observation window; in-bed proximity and path metrics are undefined."
            ),
        }

    def median(column: str) -> float | None:
        values = pd.to_numeric(entered[column], errors="coerce").dropna()
        return None if values.empty else float(values.median())

    valid = entered[["maximum_x_m", "common_age_proximity_fraction"]].dropna()
    rho = None if len(valid) < 3 else float(spearmanr(valid.iloc[:, 0], valid.iloc[:, 1]).statistic)
    return {
        "supplied_count": len(particles),
        "entered_count": len(entered),
        "entered_fraction": len(entered) / len(particles),
        "returned_upstream_count": int(entered["returned_upstream_after_entry"].sum()),
        "returned_upstream_fraction_of_entered": float(entered["returned_upstream_after_entry"].mean()),
        "final_in_bed_count": int((particles["final_state"] == "in_bed").sum()),
        "crossed_outlet_count": int(particles["crossed_outlet"].sum()),
        "median_maximum_penetration_mm": (
            None
            if median("maximum_x_m") is None
            else 1000.0 * float(median("maximum_x_m"))
        ),
        "median_common_age_proximity_fraction": median("common_age_proximity_fraction"),
        "median_common_age_overlap_fraction": median("common_age_overlap_fraction"),
        "median_common_age_minimum_clearance_over_df": median("common_age_minimum_clearance_over_df"),
        "median_inbed_backtracking_fraction": median("sampled_inbed_backtracking_fraction"),
        "median_inbed_transverse_to_axial_path": median("sampled_inbed_transverse_to_axial_path"),
        "maximum_penetration_vs_common_age_proximity_spearman_rho": rho,
        "interpretation_scope": (
            "Particle distributions describe one numerical bed realization per case; "
            "they are not independent packing-level replicates."
        ),
    }


def compare_case_summaries(summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    """Compare two size cases while preserving their single-bed scope."""
    if len(summaries) != 2:
        raise ValueError("exactly two cases are required for the size comparison")
    ordered = sorted(summaries.items(), key=lambda item: float(item[1]["df_over_dp"]))
    (small_id, small), (large_id, large) = ordered

    def value(summary: dict[str, object], key: str) -> float | None:
        """Return one optional finite summary value."""
        raw = summary.get(key)
        if raw is None:
            return None
        numeric = float(raw)
        return numeric if np.isfinite(numeric) else None

    def ratio(key: str) -> float | None:
        denominator = value(small, key)
        numerator = value(large, key)
        return (
            None
            if denominator is None or numerator is None or denominator == 0.0
            else numerator / denominator
        )

    def difference(key: str) -> float | None:
        """Return large minus small when both values are defined."""
        small_value = value(small, key)
        large_value = value(large, key)
        if small_value is None or large_value is None:
            return None
        return large_value - small_value

    small_count = int(small["supplied_count"])
    large_count = int(large["supplied_count"])
    small_size = float(small["df_over_dp"])
    large_size = float(large["df_over_dp"])
    small_volume_proxy = small_count * small_size**3
    large_volume_proxy = large_count * large_size**3
    volume_relative_difference = abs(large_volume_proxy - small_volume_proxy) / (
        0.5 * (large_volume_proxy + small_volume_proxy)
    )
    if small_count == large_count:
        comparison_basis = "equal_particle_count"
        scope = (
            "Equal supplied counts imply an eightfold fine-solid-volume difference; "
            "the comparison describes collective inlet behavior and does not isolate "
            "particle size."
        )
    elif volume_relative_difference <= 1.0e-12:
        comparison_basis = "equal_supplied_fine_solid_volume"
        scope = (
            "Exact supplied-fine-solid-volume comparison in one common bed; particle "
            "size still changes particle count, Stokes response, collision geometry, "
            "and the number of possible fine-particle interactions."
        )
    else:
        comparison_basis = "unequal_count_and_volume"
        scope = (
            "One-bed comparison with unequal particle counts and supplied fine-solid "
            "volumes; both differences remain part of the interpretation."
        )

    large_entered = int(large["entered_count"])
    if large_entered == 0:
        physical_interpretation = (
            "No larger particle entered within the saved observation window. This "
            "supports delayed entrance only; post-entry proximity, clearance and path "
            "metrics for that case remain undefined."
        )
    else:
        physical_interpretation = (
            "Entry fraction, penetration, near-surface exposure, clearance and axial "
            "backtracking are reported separately. Their measured directions determine "
            "whether the contrast arises before entry or during in-bed motion."
        )

    return {
        "smaller_size_run_id": small_id,
        "larger_size_run_id": large_id,
        "smaller_df_over_dp": small_size,
        "larger_df_over_dp": large_size,
        "smaller_supplied_count": small_count,
        "larger_supplied_count": large_count,
        "smaller_supplied_fine_solid_volume_proxy": small_volume_proxy,
        "larger_supplied_fine_solid_volume_proxy": large_volume_proxy,
        "relative_supplied_volume_difference": volume_relative_difference,
        "comparison_basis": comparison_basis,
        "smaller_entry_fraction": float(small["entered_fraction"]),
        "larger_entry_fraction": float(large["entered_fraction"]),
        "smaller_median_maximum_penetration_mm": value(small, "median_maximum_penetration_mm"),
        "larger_median_maximum_penetration_mm": value(large, "median_maximum_penetration_mm"),
        "smaller_median_common_age_proximity_fraction": value(small, "median_common_age_proximity_fraction"),
        "larger_median_common_age_proximity_fraction": value(large, "median_common_age_proximity_fraction"),
        "smaller_median_common_age_overlap_fraction": value(small, "median_common_age_overlap_fraction"),
        "larger_median_common_age_overlap_fraction": value(large, "median_common_age_overlap_fraction"),
        "smaller_median_common_age_minimum_clearance_over_df": value(small, "median_common_age_minimum_clearance_over_df"),
        "larger_median_common_age_minimum_clearance_over_df": value(large, "median_common_age_minimum_clearance_over_df"),
        "smaller_median_inbed_backtracking_fraction": value(small, "median_inbed_backtracking_fraction"),
        "larger_median_inbed_backtracking_fraction": value(large, "median_inbed_backtracking_fraction"),
        "larger_to_smaller_entry_fraction_ratio": ratio("entered_fraction"),
        "larger_to_smaller_median_penetration_ratio": ratio(
            "median_maximum_penetration_mm"
        ),
        "larger_minus_smaller_common_age_proximity_fraction": difference(
            "median_common_age_proximity_fraction"
        ),
        "larger_minus_smaller_minimum_clearance_over_df": difference(
            "median_common_age_minimum_clearance_over_df"
        ),
        "larger_to_smaller_backtracking_fraction_ratio": ratio(
            "median_inbed_backtracking_fraction"
        ),
        "both_cases_zero_outlet_crossings": int(small["crossed_outlet_count"]) == 0
        and int(large["crossed_outlet_count"]) == 0,
        "physical_interpretation": physical_interpretation,
        "scope": scope,
    }


def configure_style() -> None:
    """Apply compact Powder Technology-compatible figure defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
        }
    )


def plot_comparison(particles: pd.DataFrame, out_dir: Path) -> None:
    """Save a four-panel colorblind-safe comparison of entry-contact mechanisms."""
    configure_style()
    run_ids = list(particles["run_id"].drop_duplicates())
    styles = [("#2F5597", "o", "-"), ("#D55E00", "s", "--")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for run_id, (color, marker, linestyle) in zip(run_ids, styles, strict=False):
        run_data = particles[particles["run_id"] == run_id]
        data = run_data[run_data["entered_bed"]]
        label = rf"$d_f/d_p={float(run_data['df_over_dp'].iloc[0]):g}$"
        for ax, column, xlabel in (
            (axes[0, 0], "maximum_x_m", "Maximum penetration, $x_{max}$ (mm)"),
            (axes[0, 1], "common_age_proximity_fraction", "Near-bed exposure fraction"),
            (axes[1, 0], "common_age_minimum_clearance_over_df", r"Minimum clearance, $h_{min}/d_f$"),
        ):
            values = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy()
            if column == "maximum_x_m":
                values = values * 1000.0
            values = np.sort(values)
            if len(values):
                ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=color, linestyle=linestyle, label=label)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Cumulative fraction")
    ordered = sorted(
        (
            (float(group["df_over_dp"].iloc[0]), group)
            for _, group in particles.groupby("run_id", sort=False)
        ),
        key=lambda item: item[0],
    )
    if len(ordered) == 2:
        _, small = ordered[0]
        _, large = ordered[1]
        small_entered = small[small["entered_bed"]]
        large_entered = large[large["entered_bed"]]
        ratios = np.asarray(
            [
                large["entered_bed"].mean() / small["entered_bed"].mean(),
                large_entered["maximum_x_m"].median() / small_entered["maximum_x_m"].median(),
                large_entered["common_age_proximity_fraction"].median()
                / small_entered["common_age_proximity_fraction"].median(),
                large_entered["sampled_inbed_backtracking_fraction"].median()
                / small_entered["sampled_inbed_backtracking_fraction"].median(),
            ]
        )
        x = np.arange(len(ratios))
        finite = np.isfinite(ratios)
        axes[1, 1].axhline(1.0, color="#7B8491", linestyle="--", linewidth=0.8)
        axes[1, 1].vlines(x[finite], 1.0, ratios[finite], color="#009E73", linewidth=1.0)
        axes[1, 1].plot(x[finite], ratios[finite], "o", color="#009E73", markersize=4)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(
            ["Entry\nfraction", "$x_{max}$", "Near-bed\nexposure", "Backtracking"]
        )
        positive = ratios[finite & (ratios > 0.0)]
        if len(positive) == int(np.sum(finite)) and len(positive):
            axes[1, 1].set_yscale("log")
            axes[1, 1].set_ylim(0.08, max(3.0, 1.2 * float(np.max(positive))))
        else:
            upper = max(1.1, 1.2 * float(np.max(ratios[finite]))) if np.any(finite) else 1.1
            axes[1, 1].set_ylim(0.0, upper)
    axes[1, 1].set_ylabel(r"Larger/smaller median ratio")
    for label, ax in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat, strict=True):
        ax.text(0.02, 0.98, label, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=max(1, len(labels)), bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    for suffix, kwargs in {
        "png": {"dpi": 300},
        "pdf": {},
        "eps": {},
        "tiff": {"dpi": 500, "pil_kwargs": {"compression": "tiff_lzw"}},
    }.items():
        fig.savefig(out_dir / f"bed_proximity_mechanisms.{suffix}", **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse case specifications and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--common-entry-age", type=float, default=COMMON_ENTRY_AGE_S)
    parser.add_argument(
        "--analysis-end-time",
        type=float,
        default=None,
        help="Ignore saved frames after this elapsed physical time in seconds.",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> int:
    """Analyze all cases and write particle, summary, and figure outputs."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    summaries: dict[str, object] = {}
    for value in args.case:
        run_id, case_dir, dt_s, size_ratio = parse_case_spec(value)
        table = analyze_case(
            case_dir,
            dt_s,
            args.bed_length,
            args.common_entry_age,
            args.analysis_end_time,
        )
        table.insert(0, "run_id", run_id)
        table.insert(1, "df_over_dp", size_ratio)
        tables.append(table)
        summaries[run_id] = {
            "df_over_dp": size_ratio,
            "dt_s": dt_s,
            "case_dir": str(case_dir),
            **summarize_particles(table),
        }
    particles = pd.concat(tables, ignore_index=True)
    particles.to_csv(out_dir / "bed_proximity_particles.csv", index=False)
    summary_table = pd.DataFrame.from_dict(summaries, orient="index").rename_axis("run_id").reset_index()
    summary_table.to_csv(out_dir / "bed_proximity_summary.csv", index=False)
    (out_dir / "bed_proximity_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8"
    )
    if len(summaries) == 2:
        comparison = compare_case_summaries(summaries)
        (out_dir / "bed_proximity_pair_comparison.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8"
        )
        (out_dir / "PHYSICAL_INTERPRETATION.md").write_text(
            "# In-bed proximity mechanism\n\n"
            f"{comparison['physical_interpretation']}\n\n"
            f"Scope: {comparison['scope']}\n",
            encoding="utf-8",
        )
    plot_comparison(particles, out_dir)
    print(summary_table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
