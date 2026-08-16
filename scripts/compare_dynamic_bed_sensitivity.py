#!/usr/bin/env python3
"""Compare matched frozen- and dynamic-bed gas-swept trajectories."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_passage_module():
    """Load the shared common-horizon first-passage implementation."""
    path = Path(__file__).with_name("compare_vector_stokes_drag_sensitivity.py")
    spec = importlib.util.spec_from_file_location("passage_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump_step(path: Path) -> int:
    """Read one LIGGGHTS custom-dump timestep."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ITEM: TIMESTEP"):
                return int(next(handle).strip())
    raise ValueError(f"Missing timestep: {path}")


def read_bed_positions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read sorted type-1 IDs and positions from one custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    columns = lines[header].split()[2:]
    index = {name: columns.index(name) for name in ("id", "type", "x", "y", "z")}
    records = []
    for line in lines[header + 1 :]:
        values = line.split()
        if int(float(values[index["type"]])) == 1:
            records.append(
                (
                    int(float(values[index["id"]])),
                    float(values[index["x"]]),
                    float(values[index["y"]]),
                    float(values[index["z"]]),
                )
            )
    records.sort()
    return (
        np.asarray([row[0] for row in records], dtype=np.int64),
        np.asarray([row[1:] for row in records], dtype=float),
    )


def read_data_bed_positions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read sorted type-1 IDs and coordinates from a LIGGGHTS sphere data file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_match = next(
        (
            match
            for line in lines
            if (match := re.match(r"^\s*(\d+)\s+atoms\s*$", line)) is not None
        ),
        None,
    )
    if atom_match is None:
        raise ValueError(f"Missing atom count in data file: {path}")
    atom_count = int(atom_match.group(1))
    try:
        header = next(
            index for index, line in enumerate(lines) if line.strip().startswith("Atoms")
        )
    except StopIteration as exc:
        raise ValueError(f"Missing Atoms section in data file: {path}") from exc
    records: list[tuple[int, float, float, float]] = []
    for line in lines[header + 1 :]:
        values = line.split()
        if not values or values[0].startswith("#"):
            continue
        if len(records) >= atom_count:
            break
        if len(values) < 7:
            raise ValueError(f"Malformed sphere atom record in {path}: {line}")
        if int(float(values[1])) == 1:
            records.append(
                (
                    int(float(values[0])),
                    float(values[4]),
                    float(values[5]),
                    float(values[6]),
                )
            )
    records.sort()
    return (
        np.asarray([row[0] for row in records], dtype=np.int64),
        np.asarray([row[1:] for row in records], dtype=float),
    )


def read_data_path(case_dir: Path) -> Path:
    """Resolve the unique packed-bed data source declared by a dynamic input."""
    text = (case_dir / "in.debris_injection").read_text(encoding="utf-8")
    matches = re.findall(r"(?m)^read_data\s+(.+?)\s*$", text)
    if len(matches) != 1:
        raise ValueError(f"Expected one read_data command in {case_dir}")
    path = Path(matches[0])
    return path if path.is_absolute() else (case_dir / path).resolve()


def bed_displacement_metrics(
    case_dir: Path,
    run_id: str,
    bed_diameter_m: float = 1e-3,
    expected_bed_particle_count: int = 10000,
    selected_step: int | None = None,
) -> dict[str, float | int | str]:
    """Return bed displacement from the pre-run data state to a selected dump."""
    dumps = sorted(case_dir.glob(f"{run_id}_all_*.dump"), key=dump_step)
    if not dumps:
        raise ValueError(f"Need at least one all-particle dump in {case_dir}")
    if selected_step is not None:
        matches = [path for path in dumps if dump_step(path) == selected_step]
        if len(matches) != 1:
            raise ValueError(f"Need one dump at step {selected_step} in {case_dir}")
        selected_dump = matches[0]
    else:
        selected_dump = dumps[-1]
    data_path = read_data_path(case_dir)
    ids0, xyz0 = read_data_bed_positions(data_path)
    ids1, xyz1 = read_bed_positions(selected_dump)
    if len(ids0) != expected_bed_particle_count or not np.array_equal(ids0, ids1):
        raise ValueError(f"Dynamic-bed ID mismatch in {run_id}")
    delta = xyz1 - xyz0
    displacement = np.linalg.norm(delta, axis=1)
    component_names = ("x", "y", "z")
    component_metrics = {}
    for index, name in enumerate(component_names):
        component = delta[:, index]
        component_metrics.update(
            {
                f"bed_center_of_mass_shift_{name}_over_dp": float(
                    np.mean(component) / bed_diameter_m
                ),
                f"bed_rms_displacement_{name}_over_dp": float(
                    np.sqrt(np.mean(component**2)) / bed_diameter_m
                ),
                f"bed_q95_abs_displacement_{name}_over_dp": float(
                    np.quantile(np.abs(component), 0.95) / bed_diameter_m
                ),
            }
        )
    return {
        "bed_particle_count": len(ids0),
        "bed_rms_displacement_m": float(np.sqrt(np.mean(displacement**2))),
        "bed_q95_displacement_m": float(np.quantile(displacement, 0.95)),
        "bed_max_displacement_m": float(displacement.max()),
        "bed_rms_displacement_over_dp": float(np.sqrt(np.mean(displacement**2)) / bed_diameter_m),
        "bed_q95_displacement_over_dp": float(np.quantile(displacement, 0.95) / bed_diameter_m),
        "bed_max_displacement_over_dp": float(displacement.max() / bed_diameter_m),
        "bed_fraction_displacement_gt_1e-3_dp": float(
            np.mean(displacement / bed_diameter_m > 1.0e-3)
        ),
        "bed_fraction_displacement_gt_1e-2_dp": float(
            np.mean(displacement / bed_diameter_m > 1.0e-2)
        ),
        **component_metrics,
        "initial_state": "read_data",
        "initial_data_path": str(data_path),
        "initial_timestep": 0,
        "first_periodic_dump_step": dump_step(dumps[0]),
        "final_dump_step": dump_step(selected_dump),
    }


def parse_args() -> argparse.Namespace:
    """Parse manifest, analysis roots, project, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--frozen-analysis", required=True)
    parser.add_argument("--dynamic-analysis", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--time", type=float, default=0.04)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write paired transport and bed-motion evidence."""
    args = parse_args()
    passage = load_passage_module()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    frozen_root = Path(args.frozen_analysis).resolve()
    dynamic_root = Path(args.dynamic_analysis).resolve()
    project_root = Path(args.project_root).resolve()
    rows = []
    motion_rows = []
    bootstrap_records = []
    for case_index, record in enumerate(manifest.to_dict(orient="records")):
        frozen = passage.load_metrics(frozen_root, str(record["matched_frozen_run_id"]), args.time)
        dynamic = passage.load_metrics(dynamic_root, str(record["run_id"]), args.time)
        frozen_first_passage = passage.load_first_passage(
            frozen_root,
            str(record["matched_frozen_run_id"]),
        )
        dynamic_first_passage = passage.load_first_passage(
            dynamic_root, str(record["run_id"])
        )
        particle_id_metrics = passage.paired_particle_id_metrics(
            frozen_first_passage,
            dynamic_first_passage,
            args.time,
        )
        bootstrap = passage.paired_first_passage_bootstrap(
            frozen_first_passage,
            dynamic_first_passage,
            args.time,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed + case_index,
        )
        rows.append(
            {
                **record,
                "comparison_horizon_s": args.time,
                "particle_count_frozen": frozen["particle_count"],
                "particle_count_dynamic": dynamic["particle_count"],
                "crossing_events_frozen": frozen["crossing_events"],
                "crossing_events_dynamic": dynamic["crossing_events"],
                "event_fraction_frozen": frozen["event_fraction"],
                "event_fraction_dynamic": dynamic["event_fraction"],
                "rmst_s_frozen": frozen["rmst_s"],
                "rmst_s_dynamic": dynamic["rmst_s"],
                "rmst_lower_s_frozen": frozen["rmst_lower_s"],
                "rmst_lower_s_dynamic": dynamic["rmst_lower_s"],
                "rmst_upper_s_frozen": frozen["rmst_upper_s"],
                "rmst_upper_s_dynamic": dynamic["rmst_upper_s"],
                "delta_event_fraction": dynamic["event_fraction"] - frozen["event_fraction"],
                "relative_rmst_change": (dynamic["rmst_s"] - frozen["rmst_s"]) / frozen["rmst_s"],
                "relative_rmst_change_lower_endpoint": (
                    dynamic["rmst_lower_s"] - frozen["rmst_lower_s"]
                )
                / frozen["rmst_lower_s"],
                "relative_rmst_change_upper_endpoint": (
                    dynamic["rmst_upper_s"] - frozen["rmst_upper_s"]
                )
                / frozen["rmst_upper_s"],
                "max_abs_relative_rmst_change": max(
                    abs(
                        (dynamic["rmst_lower_s"] - frozen["rmst_lower_s"])
                        / frozen["rmst_lower_s"]
                    ),
                    abs(
                        (dynamic["rmst_upper_s"] - frozen["rmst_upper_s"])
                        / frozen["rmst_upper_s"]
                    ),
                ),
                **particle_id_metrics,
                **passage.flatten_bootstrap_intervals(bootstrap),
            }
        )
        bootstrap_records.append(
            {
                "df_over_dp": record["df_over_dp"],
                "gas_velocity_m_s": record["gas_velocity_m_s"],
                "predeclared_role": record["predeclared_role"],
                **bootstrap,
            }
        )
        case_dir = project_root / str(record["case_dir"])
        motion_rows.append({**record, **bed_displacement_metrics(case_dir, str(record["run_id"]))})
    paired = pd.DataFrame(rows)
    motion = pd.DataFrame(motion_rows)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / "dynamic_bed_paired_differences.csv", index=False)
    motion.to_csv(out / "dynamic_bed_motion.csv", index=False)
    (out / "dynamic_bed_paired_bootstrap.json").write_text(
        json.dumps(bootstrap_records, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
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
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.65))
    x = np.arange(len(paired)); width = 0.34
    axes[0].bar(x-width/2, paired["event_fraction_frozen"].to_numpy(dtype=float), width, facecolor="#DCE6F1", edgecolor="#2F5597", hatch="//", label="Frozen")
    axes[0].bar(x+width/2, paired["event_fraction_dynamic"].to_numpy(dtype=float), width, color="#009E73", edgecolor="#006B4F", label="Dynamic")
    axes[0].set_ylabel(r"$\mathit{BTC}$ at 0.04 s"); axes[0].legend(frameon=False)
    axes[1].bar(x, motion["bed_q95_displacement_over_dp"].to_numpy(dtype=float), color="#E69F00", edgecolor="#9B6A00")
    axes[1].set_ylabel(r"Bed $q_{95}$ displacement, $\Delta/d_p$")
    labels = [f"{r:g}, {u:g}" for r, u in zip(paired["df_over_dp"], paired["gas_velocity_m_s"])]
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            0.0, 1.02, label, transform=axis.transAxes, ha="left", va="bottom",
            fontweight="bold", clip_on=False,
        )
    fig.tight_layout()
    fig.savefig(out / "dynamic_bed_sensitivity.pdf")
    fig.savefig(out / "dynamic_bed_sensitivity.eps", format="eps")
    fig.savefig(out / "dynamic_bed_sensitivity.tiff", dpi=500)
    fig.savefig(out / "dynamic_bed_sensitivity.png", dpi=500)
    plt.close(fig)
    passage.plot_paired_bootstrap_intervals(
        paired,
        out,
        "dynamic_bed_paired_uncertainty",
    )
    print(paired.to_string(index=False))
    print(motion.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
