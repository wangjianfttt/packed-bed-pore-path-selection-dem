#!/usr/bin/env python3
"""Summarize exploratory CT topology across resolutions and bed realizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASE_RE = re.compile(r"b(?P<bed>\d+)_df(?P<size>0p1|0p2)_n\d+")


def identify_case(case_label: str) -> tuple[int, float]:
    """Return bed seed and size ratio encoded in an exploratory case label."""
    match = CASE_RE.fullmatch(str(case_label))
    if match is None:
        raise ValueError(f"unrecognized topology case label: {case_label}")
    return int(match.group("bed")), float(match.group("size").replace("p", "."))


def load_resolution_tables(paths: list[Path]) -> pd.DataFrame:
    """Load topology rows and require unique case-resolution combinations."""
    if not paths:
        raise ValueError("at least one topology CSV is required")
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    required = {
        "case_label",
        "voxel_size_um",
        "delta_pore_euler_density_m3",
        "clean_interface_box_dimension",
        "loaded_interface_box_dimension",
        "delta_interface_box_dimension",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"topology tables lack columns: {sorted(missing)}")
    identities = frame["case_label"].map(identify_case)
    frame["bed_seed"] = [item[0] for item in identities]
    frame["size_ratio"] = [item[1] for item in identities]
    if frame.duplicated(["case_label", "voxel_size_um"]).any():
        raise ValueError("duplicate case-resolution topology rows")
    return frame.sort_values(["bed_seed", "size_ratio", "voxel_size_um"])


def merge_internal_inventory(
    topology: pd.DataFrame, inventory: pd.DataFrame, voxel_size_um: float = 50.0
) -> pd.DataFrame:
    """Normalize interface-exponent change by realized in-bed solid fraction."""
    required = {"bed_seed", "size_ratio", "in_bed_supplied_volume_fraction"}
    missing = required.difference(inventory.columns)
    if missing:
        raise ValueError(f"inventory table lacks columns: {sorted(missing)}")
    selected = topology[np.isclose(topology["voxel_size_um"], voxel_size_um)].copy()
    merged = selected.merge(
        inventory[list(required)],
        on=["bed_seed", "size_ratio"],
        how="left",
        validate="one_to_one",
    )
    fraction = merged["in_bed_supplied_volume_fraction"].to_numpy(dtype=float)
    if not np.isfinite(fraction).all() or np.any(fraction <= 0.0):
        raise ValueError("every topology row needs a positive in-bed volume fraction")
    merged["delta_interface_per_in_bed_fraction"] = (
        merged["delta_interface_box_dimension"] / fraction
    )
    return merged.sort_values(["bed_seed", "size_ratio"])


def paired_inventory_normalized_ratios(merged: pd.DataFrame) -> pd.DataFrame:
    """Compare small and large particles within each independent bed."""
    rows: list[dict[str, float | int]] = []
    for bed_seed, group in merged.groupby("bed_seed", sort=True):
        if set(np.round(group["size_ratio"], 6)) != {0.1, 0.2} or len(group) != 2:
            raise ValueError(f"bed {bed_seed} does not contain one 0.1/0.2 pair")
        small = group[np.isclose(group["size_ratio"], 0.1)].iloc[0]
        large = group[np.isclose(group["size_ratio"], 0.2)].iloc[0]
        rows.append(
            {
                "bed_seed": int(bed_seed),
                "small_to_large_raw_interface_delta_ratio": float(
                    small["delta_interface_box_dimension"]
                    / large["delta_interface_box_dimension"]
                ),
                "small_to_large_internal_volume_ratio": float(
                    small["in_bed_supplied_volume_fraction"]
                    / large["in_bed_supplied_volume_fraction"]
                ),
                "small_to_large_inventory_normalized_interface_ratio": float(
                    small["delta_interface_per_in_bed_fraction"]
                    / large["delta_interface_per_in_bed_fraction"]
                ),
            }
        )
    return pd.DataFrame(rows)


def configure_style() -> None:
    """Apply the colour-first Powder Technology plotting style."""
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
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_summary(topology: pd.DataFrame, normalized: pd.DataFrame, out: Path) -> None:
    """Plot resolution behavior and independent-bed normalized changes."""
    configure_style()
    colors = {0.1: "#2F5597", 0.2: "#D55E00"}
    markers = {0.1: "o", 0.2: "s"}
    labels = {0.1: r"$d_f/d_p=0.10$", 0.2: r"$d_f/d_p=0.20$"}
    b401 = topology[topology["bed_seed"].eq(401)]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.75))
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.76, wspace=0.56)
    for ratio, group in b401.groupby("size_ratio", sort=True):
        group = group.sort_values("voxel_size_um", ascending=False)
        common = {
            "color": colors[ratio],
            "marker": markers[ratio],
            "linewidth": 1.15,
            "markersize": 4.5,
            "markerfacecolor": colors[ratio] if ratio == 0.1 else "white",
            "markeredgecolor": colors[ratio],
            "label": labels[ratio],
        }
        axes[0].plot(
            group["voxel_size_um"], group["delta_interface_box_dimension"], **common
        )
        axes[1].plot(
            group["voxel_size_um"],
            group["delta_pore_euler_density_m3"] / 1.0e6,
            **common,
        )
    for ratio, group in normalized.groupby("size_ratio", sort=True):
        axes[2].plot(
            group["bed_seed"],
            group["delta_interface_per_in_bed_fraction"],
            color=colors[ratio],
            marker=markers[ratio],
            linewidth=1.15,
            markersize=4.5,
            markerfacecolor=colors[ratio] if ratio == 0.1 else "white",
            markeredgecolor=colors[ratio],
        )
    axes[0].set_ylabel(r"Apparent interface-exponent change, $\Delta D_I$")
    axes[1].set_ylabel(r"Euler-density change ($10^6$ m$^{-3}$)")
    axes[2].set_ylabel(r"$\Delta D_I$/in-bed solid fraction")
    axes[0].set_xlabel(r"Voxel size ($\mu$m)")
    axes[1].set_xlabel(r"Voxel size ($\mu$m)")
    axes[2].set_xlabel("Bed realization")
    for axis in axes[:2]:
        axis.set_xticks([25, 50, 100])
        axis.set_xlim(105, 20)
    axes[2].set_xticks([401, 501, 601])
    for index, axis in enumerate(axes):
        axis.text(
            0.0,
            1.07,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            fontweight="bold",
            clip_on=False,
        )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 300}),
    ):
        fig.savefig(out.with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse topology rows, internal inventory and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-csv", action="append", required=True)
    parser.add_argument("--inventory-csv", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write combined exploratory tables, summary and colour figure."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    topology = load_resolution_tables([Path(path).resolve() for path in args.topology_csv])
    inventory = pd.read_csv(Path(args.inventory_csv).resolve())
    normalized = merge_internal_inventory(topology, inventory)
    pairs = paired_inventory_normalized_ratios(normalized)
    topology.to_csv(out / "ct_topology_all_rows.csv", index=False)
    normalized.to_csv(out / "ct_topology_inventory_normalized.csv", index=False)
    pairs.to_csv(out / "ct_topology_paired_ratios.csv", index=False)
    b401 = topology[topology["bed_seed"].eq(401)]
    summary = {
        "status": "complete_exploratory_low_loading_topology",
        "case_resolution_rows": int(len(topology)),
        "independent_beds_at_50um": sorted(normalized["bed_seed"].astype(int).unique().tolist()),
        "interface_delta_range_at_50um": {
            "minimum": float(normalized["delta_interface_box_dimension"].min()),
            "maximum": float(normalized["delta_interface_box_dimension"].max()),
        },
        "inventory_normalized_small_to_large_ratio_range": {
            "minimum": float(pairs["small_to_large_inventory_normalized_interface_ratio"].min()),
            "maximum": float(pairs["small_to_large_inventory_normalized_interface_ratio"].max()),
        },
        "b401_resolution_records": b401.to_dict(orient="records"),
        "manuscript_recommendation": "do_not_add_as_a_core_paper1_claim",
        "reason": (
            "Euler-density changes are not resolution-stable. The apparent interface-"
            "exponent changes are small and become similar between sizes after "
            "normalization by realized in-bed solid inventory, so they add little "
            "mechanistic information beyond the existing occupation/connectivity "
            "decomposition. Re-evaluate only for the terminal high-loading branch."
        ),
    }
    (out / "ct_topology_exploration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_summary(topology, normalized, out / "ct_topology_exploration")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
