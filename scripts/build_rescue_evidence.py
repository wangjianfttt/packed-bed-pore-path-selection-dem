"""Retired pre-correction evidence builder retained for audit history.

Do not execute this module to create manuscript evidence. It reads invalidated
pre-correction DEM/voxel outputs. Production evidence is generated only by the
accepted-bed transport, numerical-CT, benchmark and audited-macro pipeline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from analyze_delaunay_pore_throats import read_liggghts_centres


PAPER_ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[4]
RESCUE = PAPER_ROOT / "paper1_rescue_revision"
TABLE_DIR = RESCUE / "results" / "tables"
FIG_DIR = RESCUE / "results" / "figures"
REPORT_DIR = RESCUE / "results" / "reports"

DP = 1.0e-3
RHO_P = 2390.0
RHO_G = 0.164
MU_G = 1.96e-5
G = 9.81


def configure_style() -> None:
    """Configure a compact journal-style Matplotlib theme."""
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )


def read_json(path: Path) -> dict:
    """Read a JSON file with a clearer error if the file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stokes_drag_benchmark(
    df_over_dp: float = 0.0225,
    ug: float = 2.0,
    t_end: float | None = None,
    n: int = 500,
) -> pd.DataFrame:
    """Return the analytical velocity response for one-way Stokes drag.

    The response solves ``dv/dt = (u_g - v) / tau_p`` with
    ``tau_p = rho_p d_f^2 / (18 mu_g)``. It is a force-scale benchmark for the
    implemented drag law, not a validation of full gas-solid coupling.
    """
    df = df_over_dp * DP
    tau = RHO_P * df**2 / (18.0 * MU_G)
    if t_end is None:
        t_end = 5.0 * tau
    t = np.linspace(0.0, t_end, n)
    vx = ug * (1.0 - np.exp(-t / tau))
    drag_to_weight = 18.0 * MU_G * ug / (RHO_P * df**2 * G)
    return pd.DataFrame(
        {
            "time_s": t,
            "vx_analytical_m_s": vx,
            "ug_m_s": ug,
            "df_over_dp": df_over_dp,
            "particle_relaxation_time_s": tau,
            "stokes_drag_to_weight_ratio": drag_to_weight,
        }
    )


def ergun_pressure_gradient(epsilon: float, velocity: np.ndarray) -> np.ndarray:
    """Compute Ergun pressure gradient for a packed bed of 1 mm spheres."""
    viscous = 150.0 * MU_G * (1.0 - epsilon) ** 2 / (epsilon**3 * DP**2) * velocity
    inertial = 1.75 * RHO_G * (1.0 - epsilon) / (epsilon**3 * DP) * velocity**2
    return viscous + inertial


def build_bed_structure_table() -> pd.DataFrame:
    """Build bed-structure validation metrics from existing processed data."""
    stats = read_json(
        PROJECT
        / "data/processed/ct_pipeline_li4sio4_1mm_10k_axial_cuboid_piston_compacted/bed_stats.json"
    )
    topo = read_json(
        PROJECT
        / "data/processed/ct_pipeline_li4sio4_1mm_10k_axial_cuboid_piston_compacted/topology_metrics_effective.json"
    )
    local = pd.DataFrame(stats["local_porosity_z"])
    core = local[(local["z_center"] >= 0.002) & (local["z_center"] <= 0.0115)]
    bed_centres = read_liggghts_centres(
        RESCUE / "results/validation/paper1_rescue_bed_b401_open.data"
    )

    def coordination(relative_tolerance: float) -> float:
        pairs = cKDTree(bed_centres).query_pairs(
            DP * (1.0 + relative_tolerance), output_type="ndarray"
        )
        return 2.0 * len(pairs) / len(bed_centres)

    coordination_0pct = coordination(0.0)
    coordination_1pct = coordination(0.01)
    coordination_5pct = coordination(0.05)
    rows = [
        {
            "metric": "bed_particle_count",
            "value": 10000,
            "unit": "-",
            "interpretation": "DEM bed size used in the formal case",
        },
        {
            "metric": "bed_particle_diameter",
            "value": DP,
            "unit": "m",
            "interpretation": "bed-particle diameter",
        },
        {
            "metric": "youngs_modulus",
            "value": 90.0,
            "unit": "GPa",
            "interpretation": "rigid-bed contact stiffness without artificial softening",
        },
        {
            "metric": "packing_fraction_effective",
            "value": 1.0 - float(stats["effective_bed_porosity"]),
            "unit": "-",
            "interpretation": "effective dense-bed packing fraction",
        },
        {
            "metric": "effective_porosity",
            "value": float(stats["effective_bed_porosity"]),
            "unit": "-",
            "interpretation": "void fraction over the occupied bed height",
        },
        {
            "metric": "core_local_porosity_mean",
            "value": float(core["porosity"].mean()),
            "unit": "-",
            "interpretation": "mean porosity away from inlet/outlet wall layers",
        },
        {
            "metric": "core_local_porosity_std",
            "value": float(core["porosity"].std(ddof=0)),
            "unit": "-",
            "interpretation": "axial heterogeneity of core porosity",
        },
        {
            "metric": "contact_coordination_number_estimate_0pct",
            "value": coordination_0pct,
            "unit": "-",
            "interpretation": "centre-distance estimate using r <= dp",
        },
        {
            "metric": "coordination_number_estimate",
            "value": coordination_1pct,
            "unit": "-",
            "interpretation": "near-contact estimate using r <= 1.01 dp",
        },
        {
            "metric": "near_contact_coordination_number_estimate_5pct",
            "value": coordination_5pct,
            "unit": "-",
            "interpretation": "sensitivity estimate using r <= 1.05 dp",
        },
        {
            "metric": "largest_connected_void_fraction_effective",
            "value": float(topo["largest_connected_void_fraction"]),
            "unit": "-",
            "interpretation": "connected void fraction inside the effective bed crop",
        },
        {
            "metric": "outlet_connected_void_fraction_effective",
            "value": float(topo["outlet_connected_fraction"]),
            "unit": "-",
            "interpretation": "void fraction connected to the outlet side",
        },
    ]
    return pd.DataFrame(rows)


def build_flow_sanity_table(epsilon: float) -> pd.DataFrame:
    """Build Reynolds number and Ergun pressure-gradient sanity checks."""
    velocities = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    rep = RHO_G * velocities * DP / MU_G
    dpdx = ergun_pressure_gradient(epsilon, velocities)
    return pd.DataFrame(
        {
            "gas_velocity_m_s": velocities,
            "bed_particle_Reynolds_number": rep,
            "ergun_pressure_gradient_Pa_m": dpdx,
            "ergun_pressure_drop_over_45mm_Pa": dpdx * 0.045,
        }
    )


def build_drag_applicability_table() -> pd.DataFrame:
    """Quantify the fine-particle Reynolds range and finite-Re drag correction."""
    rows = []
    for df_over_dp in [0.0175, 0.0200, 0.0225, 0.0250, 0.0300]:
        for gas_velocity in [1.0, 1.5, 2.0, 2.5, 3.0]:
            diameter = df_over_dp * DP
            re_f = RHO_G * gas_velocity * diameter / MU_G
            correction = 1.0 + 0.15 * re_f**0.687
            rows.append(
                {
                    "df_over_dp": df_over_dp,
                    "gas_velocity_m_s": gas_velocity,
                    "fine_particle_Reynolds_number": re_f,
                    "schiller_naumann_to_stokes_drag_ratio": correction,
                    "finite_Re_drag_increment_percent": 100.0 * (correction - 1.0),
                }
            )
    return pd.DataFrame(rows)


def load_existing_response_tables() -> dict[str, pd.DataFrame]:
    """Load existing response tables used in the rescue figures."""
    return {
        "velocity": pd.read_csv(PAPER_ROOT / "tables/paper1_velocity_scan_frozen_results.csv"),
        "loading": pd.read_csv(PAPER_ROOT / "data/paper1_loading_mechanism_summary_source.csv"),
        "ct": pd.read_csv(PAPER_ROOT / "data/paper1_representative_ct_mechanisms.csv"),
        "repeat": pd.read_csv(PAPER_ROOT / "tables/formal_repeat_df00225_ug2_load3000.csv"),
        "obs": pd.read_csv(PAPER_ROOT / "tables/observation_time_sensitivity.csv"),
        "dimensionless": pd.read_csv(PAPER_ROOT / "tables/paper1_dimensionless_benchmark.csv"),
    }


def build_btc_criterion_sensitivity(velocity_table: pd.DataFrame) -> pd.DataFrame:
    """Evaluate alternative operational BTC criteria for completed cases."""
    rows = []
    thresholds = [0.005, 0.01, 0.02]
    cases = velocity_table[(velocity_table["completed"] == True) & (velocity_table["priority"] == "baseline_matrix")]
    for _, case in cases.iterrows():
        metrics_path = PROJECT / str(case["metrics_path"])
        metrics = read_json(metrics_path)
        btc_t = pd.DataFrame(metrics.get("BTC_t", []))
        for threshold in thresholds:
            crossing = btc_t[btc_t["BTC"] >= threshold] if not btc_t.empty else pd.DataFrame()
            rows.append(
                {
                    "case_name": case["case_name"],
                    "df_over_dp": case["df_over_dp"],
                    "gas_velocity_m_s": case["gas_velocity"],
                    "final_BTC": case["final_BTC"],
                    "criterion_BTC": threshold,
                    "criterion_reached": bool(len(crossing) > 0),
                    "first_crossing_time_s": float(crossing["time"].iloc[0]) if len(crossing) else np.nan,
                    "first_crossing_elapsed_s": (
                        float(crossing["time"].iloc[0] - metrics["first_output_time"]) if len(crossing) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_validation_overview(
    bed_table: pd.DataFrame,
    flow_table: pd.DataFrame,
    stokes: pd.DataFrame,
    solver_stokes: pd.DataFrame | None = None,
) -> None:
    """Create a multi-panel validation overview figure."""
    stats = read_json(
        PROJECT
        / "data/processed/ct_pipeline_li4sio4_1mm_10k_axial_cuboid_piston_compacted/bed_stats.json"
    )
    local = pd.DataFrame(stats["local_porosity_z"])
    voxel_path = (
        PROJECT
        / "data/processed/ct_pipeline_li4sio4_1mm_10k_axial_cuboid_piston_compacted/bed_voxel_effective.npz"
    )
    z = np.load(voxel_path, allow_pickle=True)
    voxel = z["voxel"]
    mid_y = voxel.shape[1] // 2
    slice_xz = voxel[:, mid_y, :].T

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.8), dpi=300, constrained_layout=True)
    ax = axes[0, 0]
    bed_z_max = float(stats["bed_z_max"])
    local_bed = local[local["z_center"] <= bed_z_max]
    ax.plot(local_bed["z_center"] * 1e3, local_bed["porosity"], color="0.15")
    ax.axhline(float(bed_table.loc[bed_table.metric == "effective_porosity", "value"].iloc[0]), color="0.45", ls="--")
    ax.set_xlabel("Height, z (mm)")
    ax.set_ylabel("Local porosity")
    ax.set_ylim(0.35, 0.48)
    ax.set_title("(a) Dense-bed porosity profile", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    ax.imshow(slice_xz, origin="lower", aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xlabel("Axial voxel index")
    ax.set_ylabel("Vertical voxel index")
    ax.set_title("(b) Effective-bed voxel slice", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]
    if solver_stokes is not None:
        ax.plot(
            solver_stokes["time_s"] * 1e3,
            solver_stokes["vx_analytical_m_s"],
            color="0.1",
            label="Analytical",
        )
        ax.plot(
            solver_stokes["time_s"] * 1e3,
            solver_stokes["vx_dem_m_s"],
            linestyle="none",
            marker="o",
            markersize=2.0,
            markerfacecolor="white",
            markeredgecolor="0.35",
            markeredgewidth=0.5,
            label="LIGGGHTS",
        )
        tau_ms = RHO_P * (0.02 * DP) ** 2 / (18.0 * MU_G) * 1e3
        time_max_ms = float(solver_stokes["time_s"].max() * 1e3)
    else:
        ax.plot(stokes["time_s"] * 1e3, stokes["vx_analytical_m_s"], color="0.1", label="Analytical")
        tau_ms = stokes["particle_relaxation_time_s"].iloc[0] * 1e3
        time_max_ms = float(stokes["time_s"].max() * 1e3)
    ax.axhline(stokes["ug_m_s"].iloc[0], color="0.5", ls="--", label=r"$u_g$")
    ax.axvline(tau_ms, color="0.35", ls=":", label=r"$\tau_p$")
    ax.set_xlim(0, time_max_ms)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Particle velocity (m/s)")
    ax.set_title("(c) Solver-level Stokes verification", loc="left", fontweight="bold", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    ax.plot(
        flow_table["gas_velocity_m_s"],
        flow_table["ergun_pressure_gradient_Pa_m"] / 1e3,
        marker="o",
        color="0.1",
    )
    ax2 = ax.twinx()
    ax2.plot(
        flow_table["gas_velocity_m_s"],
        flow_table["bed_particle_Reynolds_number"],
        marker="s",
        color="0.45",
        ls="--",
    )
    ax.set_xlabel(r"Gas velocity, $u_g$ (m/s)")
    ax.set_ylabel("Ergun gradient (kPa/m)")
    ax2.set_ylabel(r"Bed-particle Reynolds number, $Re_p$")
    ax.set_title("(d) Fixed-bed flow sanity check", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)

    fig.savefig(FIG_DIR / "rescue_validation_overview.png", dpi=500)
    fig.savefig(FIG_DIR / "rescue_validation_overview.pdf")
    plt.close(fig)


def plot_mobility_map(tables: dict[str, pd.DataFrame]) -> None:
    """Plot existing velocity-size response as a mobility map."""
    df = tables["velocity"].copy()
    df = df[(df["completed"] == True) & (df["priority"] == "baseline_matrix")]
    df["fine_particle_diameter_m"] = df["df_over_dp"] * DP
    df["Fd_over_W"] = 18.0 * MU_G * df["gas_velocity"] / (
        RHO_P * df["fine_particle_diameter_m"] ** 2 * G
    )

    fig, ax = plt.subplots(figsize=(5.4, 3.7), dpi=300, constrained_layout=True)
    markers = {1.0: "o", 2.0: "s", 3.0: "^"}
    shades = {0.02: "0.15", 0.0225: "0.45", 0.025: "0.75"}
    for _, r in df.iterrows():
        ax.scatter(
            r["Fd_over_W"],
            r["final_BTC"],
            marker=markers.get(float(r["gas_velocity"]), "o"),
            s=48,
            facecolor=shades.get(float(r["df_over_dp"]), "0.5"),
            edgecolor="black",
            linewidth=0.6,
        )
    for y, label, style in [(0.005, "0.5%", ":"), (0.01, "1%", "--"), (0.02, "2%", "-.")]:
        ax.axhline(y, color="0.55", ls=style, lw=0.85)
        ax.text(0.02, y + 0.001, f"{label} reporting level", transform=ax.get_yaxis_transform(), fontsize=6.8)
    ax.set_xlabel(r"Stokes drag-to-weight ratio, $F_d/W$")
    ax.set_ylabel(r"Final $\mathit{BTC}$")
    ax.set_title("Existing matrix: mobility coordinate", fontweight="bold", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)

    handles = []
    for ug, mk in markers.items():
        handles.append(plt.Line2D([0], [0], marker=mk, color="none", markeredgecolor="black", markerfacecolor="white", label=rf"$u_g={ug:g}$ m/s"))
    for d, c in shades.items():
        handles.append(plt.Line2D([0], [0], marker="o", color="none", markeredgecolor="black", markerfacecolor=c, label=rf"$d_f/d_p={d:g}$"))
    ax.legend(handles=handles, frameon=False, fontsize=7, ncol=2, loc="upper left")
    fig.savefig(FIG_DIR / "rescue_existing_mobility_map.png", dpi=500)
    fig.savefig(FIG_DIR / "rescue_existing_mobility_map.pdf")
    plt.close(fig)

    df.to_csv(TABLE_DIR / "rescue_existing_mobility_map_source.csv", index=False)


def plot_breakthrough_clogging_decoupling(tables: dict[str, pd.DataFrame]) -> None:
    """Plot breakthrough, blockage, and connectivity to support decoupling."""
    load = tables["loading"].copy()
    ct = tables["ct"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), dpi=300, constrained_layout=True)
    ax = axes[0]
    ax.plot(load["debris_total_number"], load["final_BTC"], marker="o", color="#b33b3b", label=r"final $\mathit{BTC}$")
    ax.set_xlabel("Injected fine-particle count")
    ax.set_ylabel(r"Final $\mathit{BTC}$", color="#b33b3b")
    ax.tick_params(axis="y", colors="#b33b3b")
    ax2 = ax.twinx()
    ax2.plot(load["debris_total_number"], load["subvoxel_max_blockage_ratio"], marker="s", color="0.2", ls="--", label="max local blockage")
    ax2.set_ylabel("Max local blockage ratio", color="0.2")
    ax2.tick_params(axis="y", colors="0.2")
    ax.set_title("(a) Loading scan remains pre-clogging", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)

    ax = axes[1]
    x = np.arange(len(ct))
    width = 0.36
    ax.bar(x - width / 2, ct["final_BTC"], width=width, color="0.65", edgecolor="black", label=r"final $\mathit{BTC}$")
    ax2 = ax.twinx()
    ax2.bar(x + width / 2, ct["subvoxel_max_blockage_ratio"], width=width, color="white", hatch="///", edgecolor="black", label="max blockage")
    ax.set_xticks(x)
    ax.set_xticklabels(["retained", "weak\nbreakthrough", "stronger\nbreakthrough"], rotation=0)
    ax.set_ylabel(r"Final $\mathit{BTC}$")
    ax2.set_ylabel("Max local blockage ratio")
    ax.set_title("(b) Breakthrough and blockage are separable", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)

    fig.savefig(FIG_DIR / "rescue_breakthrough_clogging_decoupling.png", dpi=500)
    fig.savefig(FIG_DIR / "rescue_breakthrough_clogging_decoupling.pdf")
    plt.close(fig)

    load.to_csv(TABLE_DIR / "rescue_loading_decoupling_source.csv", index=False)
    ct.to_csv(TABLE_DIR / "rescue_ct_decoupling_source.csv", index=False)


def plot_sensitivity(tables: dict[str, pd.DataFrame]) -> None:
    """Plot observation-window and seed sensitivity from existing data."""
    obs = tables["obs"]
    repeat = tables["repeat"]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), dpi=300, constrained_layout=True)
    ax = axes[0]
    ax.bar(obs["window"], obs["final_BTC"], color=["0.75", "0.25"], edgecolor="black")
    ax.set_ylabel(r"Final $\mathit{BTC}$")
    ax.set_title("(a) Observation-window sensitivity", loc="left", fontweight="bold", fontsize=9)
    ax.text(0.5, max(obs["final_BTC"]) * 0.72, "classification changes\nwhen time is extended", ha="center", fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    labels = repeat["seed_offset"].astype(str)
    ax.bar(labels, repeat["final_BTC"], color="0.65", edgecolor="black")
    ax.set_xlabel("Release-seed label")
    ax.set_ylabel(r"Final $\mathit{BTC}$")
    ax.set_title("(b) Legacy release-seed sensitivity", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(FIG_DIR / "rescue_window_seed_sensitivity.png", dpi=500)
    fig.savefig(FIG_DIR / "rescue_window_seed_sensitivity.pdf")
    plt.close(fig)


def plot_criterion_sensitivity(criterion: pd.DataFrame) -> None:
    """Plot how the number of classified breakthrough cases depends on BTC criterion."""
    summary = (
        criterion.groupby("criterion_BTC")
        .agg(reached_cases=("criterion_reached", "sum"), total_cases=("criterion_reached", "size"))
        .reset_index()
    )
    summary["not_reached_cases"] = summary["total_cases"] - summary["reached_cases"]

    fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=300, constrained_layout=True)
    x = np.arange(len(summary))
    ax.bar(x, summary["reached_cases"], color="0.35", edgecolor="black", label="reached")
    ax.bar(
        x,
        summary["not_reached_cases"],
        bottom=summary["reached_cases"],
        color="white",
        edgecolor="black",
        hatch="///",
        label="not reached",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v*100:g}%" for v in summary["criterion_BTC"]])
    ax.set_xlabel(r"Operational $\mathit{BTC}$ criterion")
    ax.set_ylabel("Number of baseline-matrix cases")
    ax.set_title("Criterion sensitivity of breakthrough classification", fontweight="bold", fontsize=9)
    ax.set_ylim(0, float(summary["total_cases"].max()) + 1.4)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG_DIR / "rescue_btc_criterion_sensitivity.png", dpi=500)
    fig.savefig(FIG_DIR / "rescue_btc_criterion_sensitivity.pdf")
    plt.close(fig)


def write_report(
    bed_table: pd.DataFrame,
    flow_table: pd.DataFrame,
    drag_applicability: pd.DataFrame,
    stokes: pd.DataFrame,
    solver_metrics: dict | None,
    tables: dict[str, pd.DataFrame],
    criterion: pd.DataFrame,
) -> None:
    """Write a Markdown evidence report for the rescue revision."""
    eps = float(bed_table.loc[bed_table.metric == "effective_porosity", "value"].iloc[0])
    phi = float(bed_table.loc[bed_table.metric == "packing_fraction_effective", "value"].iloc[0])
    cn = float(bed_table.loc[bed_table.metric == "coordination_number_estimate", "value"].iloc[0])
    tau = float(stokes["particle_relaxation_time_s"].iloc[0])
    fdw = float(stokes["stokes_drag_to_weight_ratio"].iloc[0])
    obs = tables["obs"]
    load = tables["loading"]
    ct = tables["ct"]
    criterion_summary = (
        criterion.groupby("criterion_BTC")["criterion_reached"].sum().astype(int).to_dict()
    )
    report = f"""# Rescue Evidence Report

Generated by `scripts/build_rescue_evidence.py`.

## What This Adds Against the Reviews

This evidence package directly addresses the two most damaging criticisms:

1. **Validation was missing.** The package adds a solver-level Stokes drag benchmark, packed-bed structural metrics, and Ergun fixed-bed sanity checks.
2. **Analysis was shallow.** The package reframes the existing results around breakthrough-clogging decoupling, observation-window dependence, and stochastic near-transition behavior.

## Model and Bed Sanity Checks

- Effective packing fraction: {phi:.4f}.
- Effective porosity: {eps:.4f}.
- Coordination-number estimate: {cn:.3f}.
- Effective-bed connected void fraction: {float(bed_table.loc[bed_table.metric == "largest_connected_void_fraction_effective", "value"].iloc[0]):.4f}.
- Outlet-connected void fraction: {float(bed_table.loc[bed_table.metric == "outlet_connected_void_fraction_effective", "value"].iloc[0]):.4f}.

These metrics support describing the system as a dense, connected, rigid packed bed. The global porosity over the full container is not the relevant packing metric because it includes headspace above the occupied bed.

## Stokes Drag Benchmark

For the representative near-transition case `df/dp = 0.0225`, `ug = 2.0 m/s`, the analytical particle relaxation time is {tau:.3e} s and the Stokes drag-to-weight ratio is {fdw:.3f}. A separate solver-verification case at `df/dp = 0.020`, `ug = 2.0 m/s` gives a normalized velocity RMSE of {float(solver_metrics['normalized_rmse']) if solver_metrics else float('nan'):.3e} relative to its exact relaxation solution. This verifies the numerical implementation of the velocity-dependent `fix addforce` law. It should not be described as validation of full gas-solid coupling.

Across the expanded 5 x 5 parameter matrix, the fine-particle Reynolds number is {drag_applicability.fine_particle_Reynolds_number.min():.3f}-{drag_applicability.fine_particle_Reynolds_number.max():.3f}. The corresponding Schiller-Naumann finite-Re correction would increase the Stokes drag by at most {drag_applicability.finite_Re_drag_increment_percent.max():.1f}%. This quantifies the approximation boundary rather than eliminating it.

## Fixed-Bed Flow Sanity Check

The Ergun estimates cover gas velocities from {flow_table.gas_velocity_m_s.min():.1f} to {flow_table.gas_velocity_m_s.max():.1f} m/s. Bed-particle Reynolds numbers range from {flow_table.bed_particle_Reynolds_number.min():.2f} to {flow_table.bed_particle_Reynolds_number.max():.2f}. These values define the operating range and help justify the fixed-bed scale analysis.

## Breakthrough-Clogging Decoupling

The loading scan contains {len(load)} loading levels. Final BTC remains in the weak breakthrough range ({load.final_BTC.min():.4f}-{load.final_BTC.max():.4f}), while the maximum local sub-voxel blockage ratio remains very small ({load.subvoxel_max_blockage_ratio.min():.3e}-{load.subvoxel_max_blockage_ratio.max():.3e}).

Representative CT cases also show that breakthrough can increase from {ct.final_BTC.min():.4f} to {ct.final_BTC.max():.4f} without comparable pore-network collapse: the bed-skeleton connected void fraction remains {ct.voxel_largest_connected_void_fraction.min():.4f}-{ct.voxel_largest_connected_void_fraction.max():.4f}.

## Observation-Window and Seed Sensitivity

The legacy exploratory observation-window table shows that final BTC changes from {obs.final_BTC.iloc[0]:.4f} in the standard window to {obs.final_BTC.iloc[1]:.4f} in the extended window. Because this table predates the frozen-bed production matrix, it is not manuscript-ready comparative evidence. New 0.12 s frozen-bed runs with matched settings are in progress and will replace it. The revised manuscript should not call the reported value a universal threshold.

The finite-count reporting level also changes the number of cases counted as having reached the stated response. In the existing baseline matrix, the numbers reaching 0.5%, 1%, and 2% BTC are {criterion_summary.get(0.005, 0)}, {criterion_summary.get(0.01, 0)}, and {criterion_summary.get(0.02, 0)}, respectively. The full cumulative curve and first-passage distribution therefore remain primary; the 1% value is only one count-based reporting level rather than a physical transition.

## Manuscript Implications

- Downgrade `Fd/W` to a mobility coordinate.
- Make breakthrough-clogging decoupling the main contribution.
- Replace absolute threshold language with observation-window transition language.
- Add pore-structure and validation figures before presenting the parameter scan.

## Generated Outputs

Tables:

- `rescue_bed_structure_validation.csv`
- `rescue_flow_sanity_ergun.csv`
- `rescue_drag_model_applicability.csv`
- `rescue_stokes_drag_benchmark.csv`
- `../validation/single_particle_stokes_velocity.csv`
- `../validation/single_particle_stokes_metrics.json`
- `rescue_existing_mobility_map_source.csv`
- `rescue_loading_decoupling_source.csv`
- `rescue_ct_decoupling_source.csv`
- `rescue_btc_criterion_sensitivity.csv`

Figures:

- `rescue_validation_overview.png/pdf`
- `rescue_existing_mobility_map.png/pdf`
- `rescue_breakthrough_clogging_decoupling.png/pdf`
- `rescue_window_seed_sensitivity.png/pdf`
- `rescue_btc_criterion_sensitivity.png/pdf`
- `../validation/single_particle_stokes_validation.png/pdf`
"""
    (REPORT_DIR / "rescue_evidence_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    """Refuse to regenerate invalidated pre-correction evidence."""
    raise SystemExit(
        "RETIRED: build_rescue_evidence.py reads invalidated pre-correction "
        "outputs. Use continue_corrected_campaign_pipeline.sh and the audited "
        "manuscript macro/assembly pipeline."
    )
    # The unreachable implementation below is retained only to document the
    # superseded evidence route and its former outputs.
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    bed_table = build_bed_structure_table()
    eps = float(bed_table.loc[bed_table.metric == "effective_porosity", "value"].iloc[0])
    flow_table = build_flow_sanity_table(eps)
    drag_applicability = build_drag_applicability_table()
    stokes = stokes_drag_benchmark()
    solver_csv = RESCUE / "results/validation/single_particle_stokes_velocity.csv"
    solver_json = RESCUE / "results/validation/single_particle_stokes_metrics.json"
    solver_stokes = pd.read_csv(solver_csv) if solver_csv.exists() else None
    solver_metrics = read_json(solver_json) if solver_json.exists() else None
    tables = load_existing_response_tables()
    criterion = build_btc_criterion_sensitivity(tables["velocity"])

    bed_table.to_csv(TABLE_DIR / "rescue_bed_structure_validation.csv", index=False)
    flow_table.to_csv(TABLE_DIR / "rescue_flow_sanity_ergun.csv", index=False)
    drag_applicability.to_csv(TABLE_DIR / "rescue_drag_model_applicability.csv", index=False)
    stokes.to_csv(TABLE_DIR / "rescue_stokes_drag_benchmark.csv", index=False)
    criterion.to_csv(TABLE_DIR / "rescue_btc_criterion_sensitivity.csv", index=False)

    plot_validation_overview(bed_table, flow_table, stokes, solver_stokes)
    plot_mobility_map(tables)
    plot_breakthrough_clogging_decoupling(tables)
    plot_sensitivity(tables)
    plot_criterion_sensitivity(criterion)
    write_report(bed_table, flow_table, drag_applicability, stokes, solver_metrics, tables, criterion)

    print(f"Wrote tables to {TABLE_DIR}")
    print(f"Wrote figures to {FIG_DIR}")
    print(f"Wrote report to {REPORT_DIR / 'rescue_evidence_report.md'}")


if __name__ == "__main__":
    main()
