#!/usr/bin/env python3
"""Audit numerical-CT clogging metrics at 100, 50, and 25 micrometres."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_delaunay_pore_throats import read_liggghts_centres
from analyze_open_outlet_transport import file_sha256
from analyze_geometric_clogging_branch import (
    BED_RADIUS_M,
    DOMAIN,
    axial_connected_void_area_metrics,
    axial_porosity,
    connected_void_loss_decomposition,
    void_connectivity_metrics,
    kozeny_carman_resistance_ratio,
    physical_domain_from_bed_centres,
    read_final_type2_spheres,
    voxelize_spheres,
)


RESOLUTION_TOLERANCES = {
    "baseline_porosity": 0.01,
    "combined_porosity": 0.01,
    "connectivity_loss": 0.01,
    "mean_local_porosity_loss": 0.01,
    "max_local_porosity_loss": 0.05,
    "max_axial_connected_area_loss": 0.05,
    "bottleneck_connected_area_loss": 0.05,
    "kozeny_carman_viscous_resistance_ratio": 0.05,
}

PLOT_METRICS = (
    ("combined_porosity", "Loaded-bed porosity", 1.0),
    ("connectivity_loss", "Connected-void loss (%)", 100.0),
    ("max_local_porosity_loss", "Maximum local porosity loss (%)", 100.0),
    (
        "max_axial_connected_area_loss",
        "Maximum plane-wise area loss (%)",
        100.0,
    ),
    (
        "bottleneck_connected_area_loss",
        "Bottleneck area loss (%)",
        100.0,
    ),
    (
        "kozeny_carman_viscous_resistance_ratio",
        "Axial-porosity-only resistance estimate (%)",
        100.0,
    ),
)


def build_clean_resolution_state(
    bed_centres: np.ndarray,
    voxel_size_m: float,
    domain: tuple[float, float, float] = DOMAIN,
    bed_radius_m: float = BED_RADIUS_M,
) -> dict[str, object]:
    """Build reusable clean-bed CT arrays and metrics at one resolution."""
    solid = voxelize_spheres(
        bed_centres,
        np.full(len(bed_centres), bed_radius_m),
        domain=domain,
        voxel_size=voxel_size_m,
    )
    return {
        "voxel_size_m": voxel_size_m,
        "shape": solid.shape,
        "solid": solid,
        "axial_porosity": axial_porosity(solid),
        "connectivity": void_connectivity_metrics(solid),
    }


def parse_args() -> argparse.Namespace:
    """Parse project, manifest, bed, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root")
    parser.add_argument("--manifest")
    parser.add_argument("--bed-data")
    parser.add_argument(
        "--existing-table",
        help="Reuse a completed CT resolution table and regenerate only the figure.",
    )
    parser.add_argument(
        "--topology-csv",
        action="append",
        default=[],
        help="One terminal topology table; provide exactly two to add panels (g,h).",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Write or reuse numerical tables only; defer formal figures to R.",
    )
    return parser.parse_args()


def load_topology_plot_metrics(paths: list[Path]) -> pd.DataFrame:
    """Load the declared high-loading topology triplets for plotting."""
    from summarize_high_loading_ct_topology import load_cases

    table = load_cases(paths).copy()
    clean = pd.to_numeric(
        table["clean_pore_euler_characteristic"], errors="coerce"
    ).to_numpy(dtype=float)
    loaded = pd.to_numeric(
        table["loaded_pore_euler_characteristic"], errors="coerce"
    ).to_numpy(dtype=float)
    if np.any(np.isclose(clean, 0.0)):
        raise ValueError("Topology plot cannot normalize a zero clean Euler characteristic")
    table["relative_abs_euler_change_percent"] = (
        100.0 * (np.abs(loaded) - np.abs(clean)) / np.abs(clean)
    )
    return table


def resolution_metrics(
    bed_centres: np.ndarray,
    fine_centres: np.ndarray,
    fine_radii: np.ndarray,
    voxel_size_m: float,
    domain: tuple[float, float, float] = DOMAIN,
    bed_radius_m: float = BED_RADIUS_M,
    clean_state: dict[str, object] | None = None,
) -> dict[str, float | int | bool]:
    """Compute loaded CT metrics, optionally reusing a clean-bed state."""
    state = clean_state or build_clean_resolution_state(
        bed_centres,
        voxel_size_m,
        domain=domain,
        bed_radius_m=bed_radius_m,
    )
    bed = np.asarray(state["solid"], dtype=bool)
    expected_shape = tuple(int(value) for value in state["shape"])
    if bed.shape != expected_shape or not np.isclose(
        float(state["voxel_size_m"]), voxel_size_m
    ):
        raise ValueError("clean_state does not match the requested CT resolution")
    combined = voxelize_spheres(
        fine_centres,
        fine_radii,
        domain=domain,
        voxel_size=voxel_size_m,
        initial=bed,
    )
    baseline_porosity = np.asarray(state["axial_porosity"], dtype=float)
    combined_porosity = axial_porosity(combined)
    local_loss = np.clip(
        (baseline_porosity - combined_porosity) / np.maximum(baseline_porosity, 1.0e-12),
        0.0,
        1.0,
    )
    baseline_connectivity = dict(state["connectivity"])
    combined_connectivity = void_connectivity_metrics(combined)
    decomposition = connected_void_loss_decomposition(
        baseline_connectivity, combined_connectivity
    )
    connected_area = axial_connected_void_area_metrics(
        bed, combined, voxel_size_m=voxel_size_m
    )
    baseline_connected = float(baseline_connectivity["connected_void_volume_fraction"])
    combined_connected = float(combined_connectivity["connected_void_volume_fraction"])
    connection_loss = 0.0 if baseline_connected == 0.0 else (
        baseline_connected - combined_connected
    ) / baseline_connected
    return {
        "voxel_size_m": voxel_size_m,
        "nx": bed.shape[0],
        "ny": bed.shape[1],
        "nz": bed.shape[2],
        "baseline_porosity": float(np.mean(~bed)),
        "combined_porosity": float(np.mean(~combined)),
        "baseline_connected_void_volume_fraction": baseline_connected,
        "combined_connected_void_volume_fraction": combined_connected,
        "baseline_connected_fraction_of_void": float(
            baseline_connectivity["connected_fraction_of_void"]
        ),
        "combined_connected_fraction_of_void": float(
            combined_connectivity["connected_fraction_of_void"]
        ),
        "connectivity_loss": connection_loss,
        **decomposition,
        **connected_area,
        "max_local_porosity_loss": float(np.max(local_loss)),
        "mean_local_porosity_loss": float(np.mean(local_loss)),
        "kozeny_carman_viscous_resistance_ratio": kozeny_carman_resistance_ratio(
            baseline_porosity, combined_porosity
        ),
        "baseline_reaches_outlet": bool(baseline_connectivity["reaches_outlet"]),
        "combined_reaches_outlet": bool(combined_connectivity["reaches_outlet"]),
    }


def select_highest_solid_volume_case(manifest: pd.DataFrame) -> pd.Series:
    """Select the case maximizing the intended fine-particle volume proxy."""
    required = {"debris_total_number", "df_over_dp", "run_id", "case_dir"}
    missing = required.difference(manifest.columns)
    if missing or manifest.empty:
        raise ValueError(f"Manifest cannot select CT convergence case: {sorted(missing)}")
    proxy = pd.to_numeric(manifest["debris_total_number"], errors="coerce") * pd.to_numeric(
        manifest["df_over_dp"], errors="coerce"
    ) ** 3
    if not np.isfinite(proxy.to_numpy(dtype=float)).all():
        raise ValueError("Fine-solid-volume proxy contains non-finite values")
    selected = manifest.loc[proxy.idxmax()].copy()
    selected["fine_solid_volume_proxy"] = float(proxy.max())
    return selected


def select_resolution_envelope_cases(manifest: pd.DataFrame) -> pd.DataFrame:
    """Select loading and particle-resolution envelope cases for CT auditing.

    The maximum-volume case challenges the magnitude of the reconstructed
    obstruction. The smallest-particle case at its highest available loading
    challenges whether the nominal 50 micrometre grid resolves the least
    resolved solid phase. Both are needed because convergence for a larger
    particle cannot establish convergence for a smaller particle.
    """
    required = {"debris_total_number", "df_over_dp", "run_id", "case_dir"}
    missing = required.difference(manifest.columns)
    if missing or manifest.empty:
        raise ValueError(f"Manifest cannot select CT envelope cases: {sorted(missing)}")
    frame = manifest.copy()
    frame["debris_total_number"] = pd.to_numeric(
        frame["debris_total_number"], errors="coerce"
    )
    frame["df_over_dp"] = pd.to_numeric(frame["df_over_dp"], errors="coerce")
    if not np.isfinite(
        frame[["debris_total_number", "df_over_dp"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("CT envelope selectors contain non-finite values")
    frame["fine_solid_volume_proxy"] = (
        frame["debris_total_number"] * frame["df_over_dp"] ** 3
    )

    maximum_volume = frame.loc[[frame["fine_solid_volume_proxy"].idxmax()]].copy()
    maximum_volume["selection_role"] = "maximum_intended_fine_solid_volume"

    smallest_ratio = float(frame["df_over_dp"].min())
    smallest = frame[np.isclose(frame["df_over_dp"], smallest_ratio)]
    smallest_high_load = smallest.loc[
        [smallest["debris_total_number"].idxmax()]
    ].copy()
    smallest_high_load["selection_role"] = (
        "smallest_particle_at_maximum_available_loading"
    )

    selected = pd.concat([maximum_volume, smallest_high_load], ignore_index=True)
    selected = selected.drop_duplicates(subset="run_id", keep="first")
    if len(selected) != 2:
        raise ValueError(
            "CT convergence requires distinct maximum-volume and smallest-particle "
            "envelope cases"
        )
    return selected


def validate_resolution_frame(frame: pd.DataFrame) -> None:
    """Require two terminal cases, each reconstructed at all three grid sizes."""
    required = {
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "voxel_size_m",
        *RESOLUTION_TOLERANCES,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CT resolution table lacks columns: {sorted(missing)}")
    expected = np.asarray([1.0e-4, 5.0e-5, 2.5e-5])
    if len(frame) != 6 or frame["run_id"].nunique() != 2:
        raise ValueError("CT resolution table must contain two three-level cases")
    for run_id, group in frame.groupby("run_id"):
        observed = pd.to_numeric(group["voxel_size_m"], errors="coerce").to_numpy()
        if len(observed) != 3 or not all(
            np.any(np.isclose(observed, value)) for value in expected
        ):
            raise ValueError(f"Case {run_id} lacks the 100/50/25 micrometre envelope")
    numeric = frame[list(RESOLUTION_TOLERANCES)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("CT resolution metrics contain non-finite values")


def summarize_resolution_convergence(frame: pd.DataFrame) -> dict[str, object]:
    """Summarize the predeclared 50-to-25 micrometre convergence comparison."""
    validate_resolution_frame(frame)
    row_50 = frame[np.isclose(frame["voxel_size_m"].astype(float), 5.0e-5)]
    maxima: dict[str, float] = {}
    per_case: list[dict[str, object]] = []
    for run_id, group in frame.groupby("run_id", sort=True):
        coarse = group[np.isclose(group["voxel_size_m"].astype(float), 5.0e-5)].iloc[0]
        fine = group[np.isclose(group["voxel_size_m"].astype(float), 2.5e-5)].iloc[0]
        differences = {
            metric: abs(float(coarse[metric]) - float(fine[metric]))
            for metric in RESOLUTION_TOLERANCES
        }
        per_case.append(
            {
                "run_id": str(run_id),
                "df_over_dp": float(group.iloc[0]["df_over_dp"]),
                "debris_total_number": int(group.iloc[0]["debris_total_number"]),
                "absolute_differences_50_to_25um": differences,
                "passed": all(
                    differences[metric] <= limit
                    for metric, limit in RESOLUTION_TOLERANCES.items()
                ),
            }
        )
    for metric in RESOLUTION_TOLERANCES:
        column = f"absolute_error_vs_25um_{metric}"
        values = (
            pd.to_numeric(row_50[column], errors="coerce").to_numpy(dtype=float)
            if column in row_50
            else np.asarray(
                [
                    item["absolute_differences_50_to_25um"][metric]
                    for item in per_case
                ],
                dtype=float,
            )
        )
        maxima[metric] = float(np.max(values))
    return {
        "status": "complete_resolution_envelope",
        "case_count": 2,
        "voxel_sizes_um": [100.0, 50.0, 25.0],
        "predeclared_absolute_tolerances": RESOLUTION_TOLERANCES,
        "maximum_absolute_differences_50_to_25um": maxima,
        "all_50um_metrics_within_tolerance": all(item["passed"] for item in per_case),
        "cases": per_case,
        "interpretation": (
            "Grid-sensitivity evidence for numerical-CT geometry, connected void and "
            "a porosity-derived resistance proxy; not a solved pressure-drop result."
        ),
    }


def configure_style() -> None:
    """Apply the color-first Powder Technology figure style."""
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
            "legend.frameon": False,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_resolution_convergence(
    frame: pd.DataFrame,
    out_base: Path,
    topology: pd.DataFrame | None = None,
) -> None:
    """Plot CT resolution metrics, optionally including topology responses."""
    validate_resolution_frame(frame)
    configure_style()
    styles = (
        ("#2F5597", "o", "-"),
        ("#D55E00", "s", "--"),
    )
    x = np.arange(3, dtype=float)
    resolutions = np.asarray([1.0e-4, 5.0e-5, 2.5e-5])
    panel_count = 8 if topology is not None else 6
    columns = 4 if topology is not None else 3
    fig, axes = plt.subplots(
        2,
        columns,
        figsize=(7.2, 4.4 if topology is not None else 5.0),
        constrained_layout=True,
    )
    axes_flat = axes.ravel()
    for axis, (metric, ylabel, scale) in zip(axes_flat[:6], PLOT_METRICS):
        max_difference = 0.0
        ordered_cases = sorted(
            frame.groupby("run_id", sort=False),
            key=lambda item: float(item[1]["df_over_dp"].iloc[0]),
        )
        for (run_id, group), (color, marker, linestyle) in zip(
            ordered_cases, styles
        ):
            ordered = pd.DataFrame(
                [
                    group[np.isclose(group["voxel_size_m"].astype(float), value)].iloc[0]
                    for value in resolutions
                ]
            )
            values = ordered[metric].to_numpy(dtype=float)
            if metric == "kozeny_carman_viscous_resistance_ratio":
                values = values - 1.0
            values = scale * values
            max_difference = max(max_difference, abs(float(values[1] - values[2])))
            ratio = float(ordered.iloc[0]["df_over_dp"])
            count = int(ordered.iloc[0]["debris_total_number"])
            axis.plot(
                x,
                values,
                color=color,
                marker=marker,
                linestyle=linestyle,
                markersize=4.5,
                markerfacecolor=color if marker == "o" else "white",
                markeredgecolor=color,
                label=rf"$d_f/d_p={ratio:g}$, $N_f={count:,}$",
            )
        axis.axvspan(1.85, 2.15, color="#EDF3FA", linewidth=0)
        axis.set_xticks(x, ["100", "50", "25"])
        axis.set_xlabel(r"Voxel size ($\mu$m)")
        axis.set_ylabel(ylabel)
        axis.text(
            0.97,
            0.96,
            rf"max $|50-25|={max_difference:.3g}$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#24303B",
        )
    if topology is not None:
        topology_styles = {
            "b401_df0p1_n30000": ("#2F5597", "o", "-", 0.10),
            "b401_df0p2_n30000": ("#D55E00", "s", "--", 0.20),
        }
        topology_metrics = (
            (
                "delta_interface_box_dimension",
                r"Apparent increment, $\Delta D_I$",
            ),
            (
                "relative_abs_euler_change_percent",
                r"Euler response, $\Delta|\chi|/|\chi_0|$ (%)",
            ),
        )
        for axis, (metric, ylabel) in zip(axes_flat[6:], topology_metrics):
            for label, group in topology.groupby("case_label", sort=True):
                color, marker, linestyle, ratio = topology_styles[str(label)]
                ordered = group.set_index(group["voxel_size_um"].astype(float)).loc[
                    [100.0, 50.0, 25.0]
                ]
                axis.plot(
                    x,
                    ordered[metric].to_numpy(dtype=float),
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    markersize=4.5,
                    markerfacecolor=color if marker == "o" else "white",
                    markeredgecolor=color,
                    label=rf"$d_f/d_p={ratio:.2f}$, $N_f=30\,000$",
                )
            axis.axhline(0.0, color="#7A8491", linewidth=0.75, linestyle=":")
            axis.axvspan(1.85, 2.15, color="#EDF3FA", linewidth=0)
            axis.set_xticks(x, ["100", "50", "25"])
            axis.set_xlabel(r"Voxel size ($\mu$m)")
            axis.set_ylabel(ylabel)
            if metric == "delta_interface_box_dimension":
                axis.ticklabel_format(
                    axis="y", style="sci", scilimits=(-2, 2), useMathText=True
                )
                axis.yaxis.get_offset_text().set_x(1.0)
                axis.yaxis.get_offset_text().set_ha("right")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.4,
        handlelength=2.4,
    )
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None:
        layout_engine.set(rect=(0.0, 0.0, 1.0, 0.92))
    for index, axis in enumerate(axes_flat[:panel_count]):
        axis.text(
            0.0,
            1.03,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def write_figure_metadata(
    out_table: Path,
    input_paths: list[Path],
    topology: pd.DataFrame | None,
) -> Path:
    """Record panel scope and hashes for the staged CT-resolution figure."""
    base = out_table.with_suffix("")
    output_paths = [base.with_suffix(suffix) for suffix in (".pdf", ".eps", ".tiff", ".png")]
    missing = [str(path) for path in output_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"CT resolution figure outputs missing: {missing}")
    payload = {
        "schema_version": 1,
        "status": "complete",
        "panel_count": 8 if topology is not None else 6,
        "topology_panels_included": topology is not None,
        "topology_case_labels": (
            sorted(topology["case_label"].astype(str).unique().tolist())
            if topology is not None
            else []
        ),
        "input_sha256": {str(path): file_sha256(path) for path in input_paths},
        "output_sha256": {
            path.suffix.lstrip("."): file_sha256(path) for path in output_paths
        },
        "scope": (
            "Numerical-CT grid sensitivity; topology panels are finite-resolution "
            "morphological descriptors, not proof of a clogging phase transition."
        ),
    }
    metadata = base.with_name(f"{base.name}_figure").with_suffix(".json")
    metadata.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    """Run the three-level CT audit on both resolution-envelope cases."""
    args = parse_args()
    out = Path(args.out).resolve()
    if args.existing_table:
        if any((args.project_root, args.manifest, args.bed_data)):
            raise ValueError(
                "--existing-table cannot be combined with project, manifest, or bed inputs"
            )
        if len(args.topology_csv) not in {0, 2}:
            raise ValueError("Provide either zero or exactly two --topology-csv inputs")
        frame = pd.read_csv(Path(args.existing_table).resolve())
        topology = (
            load_topology_plot_metrics(
                [Path(path).resolve() for path in args.topology_csv]
            )
            if args.topology_csv
            else None
        )
        if not args.no_plot:
            plot_resolution_convergence(frame, out.with_suffix(""), topology=topology)
            write_figure_metadata(
                out,
                [Path(args.existing_table).resolve()]
                + [Path(path).resolve() for path in args.topology_csv],
                topology,
            )
        return 0
    if not all((args.project_root, args.manifest, args.bed_data)):
        raise ValueError(
            "--project-root, --manifest, and --bed-data are required for CT reconstruction"
        )
    if args.topology_csv:
        raise ValueError("Topology panels can be added only with --existing-table")
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    selected_cases = select_resolution_envelope_cases(manifest)
    bed_data_path = Path(args.bed_data).resolve()
    bed_data_sha256 = file_sha256(bed_data_path)
    bed_centres = read_liggghts_centres(bed_data_path)
    physical_domain = physical_domain_from_bed_centres(bed_centres)
    domain_upper = np.asarray(physical_domain, dtype=float)
    bed_centres = bed_centres[
        np.all(bed_centres + BED_RADIUS_M > 0.0, axis=1)
        & np.all(bed_centres - BED_RADIUS_M < domain_upper, axis=1)
    ]
    voxel_sizes = (1.0e-4, 5.0e-5, 2.5e-5)
    clean_states = {
        voxel_size: build_clean_resolution_state(
            bed_centres,
            voxel_size,
            domain=physical_domain,
        )
        for voxel_size in voxel_sizes
    }
    rows = []
    for _, selected in selected_cases.iterrows():
        case_dir = project / str(selected["case_dir"])
        fine_centres, fine_radii, final_step = read_final_type2_spheres(
            case_dir, domain=physical_domain
        )
        case_rows = []
        for voxel_size in voxel_sizes:
            case_rows.append(
                {
                    "run_id": selected["run_id"],
                    "df_over_dp": selected["df_over_dp"],
                    "debris_total_number": selected["debris_total_number"],
                    "final_dump_timestep": final_step,
                    "fine_particles_intersecting_bed": len(fine_centres),
                    "fine_solid_volume_proxy": selected["fine_solid_volume_proxy"],
                    "selection_role": selected["selection_role"],
                    "selection_rule": (
                        "maximum intended fine-solid volume and smallest particle "
                        "at maximum available loading"
                    ),
                    "accepted_bed_data_path": str(bed_data_path),
                    "accepted_bed_data_sha256": bed_data_sha256,
                    **resolution_metrics(
                        bed_centres,
                        fine_centres,
                        fine_radii,
                        voxel_size,
                        domain=physical_domain,
                        clean_state=clean_states[voxel_size],
                    ),
                }
            )
        case_frame = pd.DataFrame(case_rows).sort_values(
            "voxel_size_m", ascending=False
        )
        finest = case_frame.iloc[-1]
        for metric in RESOLUTION_TOLERANCES:
            denominator = max(abs(float(finest[metric])), 1.0e-12)
            case_frame[f"absolute_error_vs_25um_{metric}"] = np.abs(
                case_frame[metric] - float(finest[metric])
            )
            case_frame[f"relative_error_vs_25um_{metric}"] = (
                case_frame[f"absolute_error_vs_25um_{metric}"] / denominator
            )
        rows.append(case_frame)
    frame = pd.concat(rows, ignore_index=True).sort_values(
        ["selection_role", "voxel_size_m"], ascending=[True, False]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = summarize_resolution_convergence(frame)
    out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if not args.no_plot:
        plot_resolution_convergence(frame, out.with_suffix(""))
        write_figure_metadata(out, [out], None)
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
