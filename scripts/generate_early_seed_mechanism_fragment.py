#!/usr/bin/env python3
"""Generate a bounded main-text paragraph from pre-breakthrough seed repeats."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse verified early-time tables and manuscript output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--endpoint-cases", required=True)
    parser.add_argument("--evolution-cases", required=True)
    parser.add_argument("--evolution-metrics", required=True)
    parser.add_argument("--persistence", required=True)
    parser.add_argument("--membership", required=True)
    parser.add_argument("--geometry-summary", required=True)
    parser.add_argument("--geometry-cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--provenance", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    """Reject an evidence table that lacks required columns."""
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks columns: {sorted(missing)}")


def valid_digest(values: pd.Series) -> bool:
    """Return whether every string is a lowercase hexadecimal SHA-256 digest."""
    return bool(values.astype(str).str.fullmatch(r"[0-9a-f]{64}").all())


def group_mask(
    frame: pd.DataFrame, group: str, reference_bed: int = 401, reference_release: int = 401
) -> pd.Series:
    """Select release-seed or packed-bed-seed repeats without pooling both designs."""
    if group == "release_seed":
        return frame["bed_seed"].astype(int) == reference_bed
    if group == "packing_seed":
        return frame["release_seed"].astype(int) == reference_release
    raise ValueError(f"unknown repeat group: {group}")


def summarize_inputs(paths: dict[str, Path]) -> dict[str, object]:
    """Validate tables and recompute every number used in the paragraph."""
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    endpoint = pd.read_csv(paths["endpoint_cases"])
    evolution = pd.read_csv(paths["evolution_cases"])
    metrics = pd.read_csv(paths["evolution_metrics"])
    persistence = pd.read_csv(paths["persistence"])
    membership = pd.read_csv(paths["membership"])
    geometry_summary = None
    geometry_cases = None
    if "geometry_summary" in paths or "geometry_cases" in paths:
        if not {"geometry_summary", "geometry_cases"}.issubset(paths):
            raise ValueError("both early-cohort geometry inputs are required")
        geometry_summary = json.loads(
            paths["geometry_summary"].read_text(encoding="utf-8")
        )
        geometry_cases = pd.read_csv(paths["geometry_cases"])

    if not (
        summary.get("status") == "diagnostic_only_not_terminal"
        and int(summary.get("case_count", 0)) == 7
        and np.isclose(float(summary.get("df_over_dp", np.nan)), 0.0225)
        and np.isclose(float(summary.get("gas_velocity_m_s", np.nan)), 2.0)
        and np.isclose(float(summary.get("analysis_time_s", np.nan)), 0.01944)
    ):
        raise ValueError("early seed summary does not match the declared comparison")

    common = {
        "run_id",
        "bed_seed",
        "release_seed",
        "observed_particle_count",
        "upstream_count",
        "in_bed_count",
        "downstream_count",
    }
    require_columns(
        endpoint,
        common | {"source_dump_sha256", "analysis_time_s"},
        "endpoint cases",
    )
    require_columns(
        evolution,
        common | {"source_dump_sha256", "elapsed_time_s", "timestep"},
        "evolution cases",
    )
    for label, frame in (("endpoint", endpoint), ("evolution", evolution)):
        if not valid_digest(frame["source_dump_sha256"]):
            raise ValueError(f"{label} cases contain invalid source-dump hashes")
        closure = (
            frame["upstream_count"].astype(int)
            + frame["in_bed_count"].astype(int)
            + frame["downstream_count"].astype(int)
        )
        if not (closure == frame["observed_particle_count"].astype(int)).all():
            raise ValueError(f"{label} particle accounting does not close")
        if (frame["downstream_count"].astype(int) != 0).any():
            raise ValueError(f"{label} contains an outlet event")
    if endpoint["run_id"].nunique() != 7 or len(endpoint) != 7:
        raise ValueError("endpoint table must contain seven unique cases")
    if not (endpoint["observed_particle_count"].astype(int) == 3000).all():
        raise ValueError("endpoint cases must contain 3,000 observed particles")
    if evolution["run_id"].nunique() != 7:
        raise ValueError("evolution table must contain seven cases")
    steps_per_run = evolution.groupby("run_id")["timestep"].nunique()
    if len(steps_per_run) != 7 or not (steps_per_run == 25).all():
        raise ValueError("each repeat must contain 25 common time frames")

    require_columns(
        metrics,
        {"seed_source", "metric", "elapsed_time_s", "coefficient_of_variation"},
        "evolution metrics",
    )
    variability: dict[str, dict[str, float]] = {}
    for group in ("release_seed", "packing_seed"):
        variability[group] = {}
        for metric in ("in_bed_x90_m", "in_bed_xmax_m"):
            selected = metrics[
                (metrics["seed_source"] == group)
                & (metrics["metric"] == metric)
                & (pd.to_numeric(metrics["elapsed_time_s"], errors="coerce") >= 0.006)
            ]
            values = pd.to_numeric(
                selected["coefficient_of_variation"], errors="coerce"
            ).dropna()
            if values.empty or not np.isfinite(values).all():
                raise ValueError(f"missing post-supply variability for {group}/{metric}")
            variability[group][metric] = float(values.max())

    require_columns(
        persistence,
        {
            "run_id",
            "bed_seed",
            "release_seed",
            "elapsed_time_s",
            "leader_changed_from_previous",
            "adjacent_cohort_jaccard",
            "first_post_supply_cohort_jaccard",
            "same_leader_as_first_post_supply",
        },
        "cohort persistence",
    )
    if persistence["run_id"].nunique() != 7:
        raise ValueError("persistence table must contain seven cases")
    if not (persistence.groupby("run_id").size() == 17).all():
        raise ValueError("each repeat must contain 17 post-supply cohort frames")
    cohort: dict[str, dict[str, float | int]] = {}
    for group in ("release_seed", "packing_seed"):
        selected = persistence[group_mask(persistence, group)]
        per_run = []
        for _, run in selected.groupby("run_id"):
            ordered = run.sort_values("elapsed_time_s")
            per_run.append(
                {
                    "switches": int(
                        pd.to_numeric(
                            ordered["leader_changed_from_previous"], errors="coerce"
                        ).fillna(0).sum()
                    ),
                    "adjacent": float(
                        pd.to_numeric(
                            ordered["adjacent_cohort_jaccard"], errors="coerce"
                        ).dropna().median()
                    ),
                    "first_final": float(ordered.iloc[-1]["first_post_supply_cohort_jaccard"]),
                    "same_leader": int(ordered.iloc[-1]["same_leader_as_first_post_supply"]),
                }
            )
        expected = 5 if group == "release_seed" else 3
        if len(per_run) != expected:
            raise ValueError(f"{group} must contain {expected} controlled repeats")
        cohort[group] = {
            "case_count": expected,
            "median_switches": float(np.median([row["switches"] for row in per_run])),
            "median_adjacent_jaccard": float(
                np.median([row["adjacent"] for row in per_run])
            ),
            "median_first_final_jaccard": float(
                np.median([row["first_final"] for row in per_run])
            ),
            "same_leader_count": int(sum(row["same_leader"] for row in per_run)),
        }

    require_columns(
        membership,
        {"run_id", "elapsed_time_s", "particle_id", "descending_axial_rank", "cohort_size"},
        "cohort membership",
    )
    if membership.duplicated(["run_id", "elapsed_time_s", "particle_id"]).any():
        raise ValueError("cohort membership contains duplicate particle IDs")
    early = membership[np.isclose(membership["elapsed_time_s"].astype(float), 0.00648)]
    if early["run_id"].nunique() != 7 or not (early.groupby("run_id").size() == 30).all():
        raise ValueError("6.48 ms leading cohorts must contain 30 particles per case")
    if not (early.groupby("run_id")["descending_axial_rank"].max() == 30).all():
        raise ValueError("early cohort ranks are incomplete")

    geometry = None
    if geometry_summary is not None and geometry_cases is not None:
        if not (
            geometry_summary.get("status")
            == "complete_bounded_prebreakthrough_geometry_test"
            and int(geometry_summary.get("case_count", 0)) == 7
            and int(geometry_summary.get("particle_count", 0)) == 21000
            and np.isclose(
                float(geometry_summary.get("reference_time_s", np.nan)), 0.00648
            )
        ):
            raise ValueError("early-cohort geometry summary is incomplete")
        geometry_columns = {
            "run_id",
            "bed_seed",
            "release_seed",
            "particle_count",
            "leading_count",
            "alignment_auc_for_leading",
            "route_capacity_auc_for_leading",
            "route_capacity_median_difference_leading_minus_nonleading_over_df",
            "best_alignment_top_cohort_overlap",
            "best_alignment_overlap_expected_random",
        }
        require_columns(geometry_cases, geometry_columns, "early-cohort geometry cases")
        if not (
            len(geometry_cases) == 7
            and geometry_cases["run_id"].nunique() == 7
            and (geometry_cases["particle_count"].astype(int) == 3000).all()
            and (geometry_cases["leading_count"].astype(int) == 30).all()
            and set(geometry_cases["run_id"]) == set(early["run_id"])
        ):
            raise ValueError("early-cohort geometry cases do not match the seven repeats")
        geometry = {}
        for group in ("release_seed", "packing_seed"):
            selected = geometry_cases[group_mask(geometry_cases, group)]
            expected = 5 if group == "release_seed" else 3
            if len(selected) != expected:
                raise ValueError(f"geometry {group} must contain {expected} repeats")
            geometry[group] = {
                "case_count": expected,
                "median_alignment_auc": float(
                    selected["alignment_auc_for_leading"].median()
                ),
                "minimum_alignment_auc": float(
                    selected["alignment_auc_for_leading"].min()
                ),
                "maximum_alignment_auc": float(
                    selected["alignment_auc_for_leading"].max()
                ),
                "median_route_capacity_auc": float(
                    selected["route_capacity_auc_for_leading"].median()
                ),
                "minimum_route_capacity_auc": float(
                    selected["route_capacity_auc_for_leading"].min()
                ),
                "maximum_route_capacity_auc": float(
                    selected["route_capacity_auc_for_leading"].max()
                ),
                "median_route_capacity_difference": float(
                    selected[
                        "route_capacity_median_difference_leading_minus_nonleading_over_df"
                    ].median()
                ),
            }
        geometry["zero_best_alignment_overlap_cases"] = int(
            (geometry_cases["best_alignment_top_cohort_overlap"].astype(int) == 0).sum()
        )
        geometry["one_best_alignment_overlap_cases"] = int(
            (geometry_cases["best_alignment_top_cohort_overlap"].astype(int) == 1).sum()
        )
        expected_values = geometry_cases[
            "best_alignment_overlap_expected_random"
        ].to_numpy(dtype=float)
        if not np.allclose(expected_values, 0.3):
            raise ValueError("best-alignment overlap random expectation must be 0.3")
        geometry["random_expected_overlap"] = 0.3

    return {
        "df_over_dp": 0.0225,
        "gas_velocity_m_s": 2.0,
        "supply_end_time_s": 0.006,
        "endpoint_time_s": 0.01944,
        "common_frame_count": 25,
        "variability": variability,
        "cohort": cohort,
        "geometry": geometry,
    }


def render(values: dict[str, object]) -> str:
    """Render a concise SCI-style paragraph with explicit interpretation bounds."""
    variability = values["variability"]
    cohort = values["cohort"]
    release = cohort["release_seed"]
    packing = cohort["packing_seed"]
    paragraph = (
        "At $d_f/d_p=0.0225$ and $u_g=\\SI{2.0}{m/s}$, five release-seed "
        "repeats and three independently packed beds were compared. Across the 25 common frames "
        "through \\SI{19.44}{ms}, no outlet event occurred. After supply, maximum coefficients "
        "of variation for $x_{90}$ were "
        f"{100.0 * variability['release_seed']['in_bed_x90_m']:.2f}\\%/"
        f"{100.0 * variability['packing_seed']['in_bed_x90_m']:.2f}\\% for release/bed "
        "variation, compared with "
        f"{100.0 * variability['release_seed']['in_bed_xmax_m']:.2f}\\%/"
        f"{100.0 * variability['packing_seed']['in_bed_xmax_m']:.2f}\\% for $x_{{\\max}}$. "
        "Leading-1\\% adjacent-frame Jaccard overlaps were "
        f"{release['median_adjacent_jaccard']:.3f}/{packing['median_adjacent_jaccard']:.3f}, "
        "but first-to-final overlap was "
        f"{release['median_first_final_jaccard']:.3f}; median leader switches were "
        f"{release['median_switches']:.0f}/{packing['median_switches']:.0f}. The stable "
        "population front therefore contained a gradually exchanging set of leading pore paths. "
    )
    geometry = values.get("geometry")
    if geometry is not None:
        release_geometry = geometry["release_seed"]
        packing_geometry = geometry["packing_seed"]
        paragraph += (
            "Initial-position alignment AUC values were "
            f"{release_geometry['median_alignment_auc']:.3f}/"
            f"{packing_geometry['median_alignment_auc']:.3f}, and widest-route-capacity "
            "AUC values were "
            f"{release_geometry['median_route_capacity_auc']:.3f}/"
            f"{packing_geometry['median_route_capacity_auc']:.3f}. Initial transverse "
            "position did not preselect this leading cohort, and favorable inlet alignment "
            "was insufficient to identify the early front. These metrics do not identify "
            "a unique post-release cause. "
            "The 30 best-aligned particles overlapped the "
            f"leading cohort by 0 members in {geometry['zero_best_alignment_overlap_cases']} "
            f"cases and 1 in {geometry['one_best_alignment_overlap_cases']}; random selection "
            f"would give {geometry['random_expected_overlap']:.1f} member on average. "
        )
    paragraph += (
        "These repeats constrain the pre-breakthrough mechanism; they do not estimate "
        "population-level uncertainty or terminal \\BTC{} variability.\n"
    )
    return paragraph


def main() -> int:
    """Validate evidence, write the LaTeX fragment and record its provenance."""
    args = parse_args()
    paths = {
        "summary": Path(args.summary).resolve(),
        "endpoint_cases": Path(args.endpoint_cases).resolve(),
        "evolution_cases": Path(args.evolution_cases).resolve(),
        "evolution_metrics": Path(args.evolution_metrics).resolve(),
        "persistence": Path(args.persistence).resolve(),
        "membership": Path(args.membership).resolve(),
        "geometry_summary": Path(args.geometry_summary).resolve(),
        "geometry_cases": Path(args.geometry_cases).resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    values = summarize_inputs(paths)
    out = Path(args.out).resolve()
    provenance = Path(args.provenance).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(values), encoding="utf-8")
    record = {
        "status": "complete_bounded_prebreakthrough_mechanism",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "values": values,
        "output": {"path": str(out), "sha256": sha256(out)},
        "claim_boundary": (
            "Pre-breakthrough case-level mechanism comparison only; not terminal BTC "
            "uncertainty and not an independent-particle confidence interval."
        ),
    }
    provenance.parent.mkdir(parents=True, exist_ok=True)
    provenance.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
