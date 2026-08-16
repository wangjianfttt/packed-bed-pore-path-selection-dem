"""Prepare a case manifest for Paper 1 rescue simulations.

The script creates a manifest-first queue for the additional DEM evidence
requested by reviewers. It does not assume that a working LIGGGHTS generator is
available in the current checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PAPER_ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[4]
RESCUE = PAPER_ROOT / "paper1_rescue_revision"
CASE_ROOT = PROJECT / "cases/clogging_scan/paper1_rescue_revision"
OUT_TABLE = RESCUE / "results/tables/rescue_case_manifest.csv"
RUN_QUEUE = RESCUE / "results/reports/rescue_run_queue.sh"


def format_float(value: float | str) -> str:
    """Return a filesystem-friendly float label."""
    if isinstance(value, str):
        value = float(value)
    return f"{value:g}".replace(".", "p")


def is_scalar_number(value: object) -> bool:
    """Return True if a value is a single numeric scalar."""
    if pd.isna(value):
        return False
    text = str(value)
    if text == "NA" or ";" in text:
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


def load_completed_cases() -> pd.DataFrame:
    """Load only completed open-outlet rescue cases.

    Legacy production inputs used a closed downstream wall and measured wall
    arrival rather than plane crossing. Those tables are intentionally excluded
    from completion matching and retained only for audit history.
    """
    paths = [RESCUE / "results/tables/rescue_open_transport_results.csv"]
    frames = []
    for path in paths:
        if path.exists():
            df = pd.read_csv(path)
            df["source_table"] = path.name
            frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def is_completed(
    row: pd.Series,
    completed: pd.DataFrame,
    bed_seed: int | None = None,
    release_seed: int | None = None,
) -> tuple[bool, str]:
    """Check whether a planned transport case is already represented."""
    if completed.empty or not is_scalar_number(row["df_over_dp"]) or not is_scalar_number(row["gas_velocity_m_s"]):
        return False, ""
    df = float(row["df_over_dp"])
    ug = float(str(row["gas_velocity_m_s"]).split(";")[0])
    mask = np.isclose(completed.get("df_over_dp", np.nan).astype(float), df, atol=1e-9)
    if "gas_velocity" in completed:
        mask &= np.isclose(completed["gas_velocity"].astype(float), ug, atol=1e-9)
    elif "gas_velocity_m_s" in completed:
        mask &= np.isclose(completed["gas_velocity_m_s"].astype(float), ug, atol=1e-9)
    if "completed" in completed:
        completed_flag = completed["completed"]
        completed_flag = completed_flag.where(completed_flag.notna(), True).astype(bool)
        mask &= completed_flag
    # All legacy frozen-bed rows use the single packing realization b401.
    # seed_offset controls fine-particle release only; it is not a packing seed.
    if bed_seed is not None and int(bed_seed) != 401:
        return False, ""
    if release_seed is not None and "seed_offset" in completed:
        mask &= completed["seed_offset"].fillna(-999999).astype(int).eq(int(release_seed))
    matches = completed[mask]
    if len(matches) == 0:
        return False, ""
    names = matches.get("case_name", pd.Series(["existing_case"] * len(matches))).astype(str).tolist()
    return True, ";".join(names[:3])


def expand_plan(plan: pd.DataFrame, completed: pd.DataFrame) -> pd.DataFrame:
    """Expand the rescue simulation matrix into concrete case rows."""
    rows = []
    idx = 1
    for _, row in plan.iterrows():
        group = row["group"]
        purpose = row["purpose"]
        df_value = row["df_over_dp"]
        ug_value = row["gas_velocity_m_s"]
        obs = row["observation_times_s"]
        if not is_scalar_number(df_value) or not is_scalar_number(ug_value):
            rows.append(
                {
                    "case_id": f"rescue_meta_{idx:04d}",
                    "group": group,
                    "purpose": purpose,
                    "df_over_dp": df_value,
                    "gas_velocity_m_s": ug_value,
                    "bed_seed": "NA",
                    "release_seed": "NA",
                    "observation_time_s": obs,
                    "priority": row["priority"],
                    "status": "analysis_or_validation_task",
                    "existing_case_match": "",
                    "case_dir": "",
                    "reviewer_issue": reviewer_issue(group, purpose),
                }
            )
            idx += 1
            continue

        bed_seed_count = int(row["bed_seed_count"])
        release_seed_count = int(row["release_seed_count"])
        bed_seeds = [401] if bed_seed_count <= 1 else [401 + 100 * i for i in range(bed_seed_count)]
        release_seeds = [401] if release_seed_count <= 1 else [401 + 100 * i for i in range(release_seed_count)]
        obs_times = str(obs).split(";")

        for bed_seed in bed_seeds:
            for release_seed in release_seeds:
                for obs_time in obs_times:
                    completed_flag, match = is_completed(
                        row,
                        completed,
                        bed_seed=bed_seed,
                        release_seed=release_seed,
                    )
                    # Existing frozen runs cover only the approximately 0.04 s
                    # observation window. Longer windows require new trajectories.
                    if float(obs_time) > 0.0405:
                        completed_flag, match = False, ""
                    if group == "validation" and purpose == "single_particle_stokes_drag":
                        completed_flag, match = True, "solver_level_stokes_validation"
                    case_id = (
                        f"rescue_{group}_df{format_float(df_value)}_ug{format_float(ug_value)}"
                        f"_b{bed_seed}_r{release_seed}_t{format_float(obs_time)}"
                    )
                    case_dir = CASE_ROOT / case_id
                    rows.append(
                        {
                            "case_id": case_id,
                            "group": group,
                            "purpose": purpose,
                            "df_over_dp": float(df_value),
                            "gas_velocity_m_s": float(ug_value),
                            "bed_seed": bed_seed,
                            "release_seed": release_seed,
                            "observation_time_s": float(obs_time),
                            "priority": row["priority"],
                            "status": "already_completed" if completed_flag else "planned",
                            "existing_case_match": match,
                            "case_dir": str(case_dir.relative_to(PROJECT)),
                            "reviewer_issue": reviewer_issue(group, purpose),
                        }
                    )
                    idx += 1
    return pd.DataFrame(rows)


def reviewer_issue(group: str, purpose: str) -> str:
    """Map planned cases to the reviewer issue they address."""
    if group == "validation":
        return "model validation and methodological rigor"
    if group == "baseline_matrix":
        return "insufficient parameter space"
    if group in {"packing_seed", "release_seed"}:
        return "stochasticity and single-packing limitation"
    if group == "observation_window":
        return "threshold dependence on observation time"
    if group == "criterion_sensitivity":
        return "1% BTC criterion justification"
    return purpose


def write_case_descriptors(manifest: pd.DataFrame) -> None:
    """Write one JSON descriptor per planned case."""
    CASE_ROOT.mkdir(parents=True, exist_ok=True)
    for _, row in manifest[manifest["status"] == "planned"].iterrows():
        case_dir = PROJECT / row["case_dir"]
        case_dir.mkdir(parents=True, exist_ok=True)
        descriptor = row.to_dict()
        descriptor["note"] = (
            "Descriptor only. Connect this case to the active LIGGGHTS generator "
            "before execution."
        )
        with (case_dir / "case_descriptor.json").open("w", encoding="utf-8") as f:
            json.dump(descriptor, f, indent=2)


def write_run_queue(manifest: pd.DataFrame) -> None:
    """Write a shell queue with explicit TODO commands for planned cases."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Rescue DEM case queue.",
        "# These are descriptors; connect each case to the current LIGGGHTS generator before execution.",
        "",
    ]
    for _, row in manifest[manifest["status"] == "planned"].iterrows():
        lines.append(f"# {row['case_id']} | {row['reviewer_issue']}")
        lines.append(f"# case_dir={row['case_dir']}")
        lines.append(
            "# TODO: generate LIGGGHTS input with "
            f"df_over_dp={row['df_over_dp']}, ug={row['gas_velocity_m_s']}, "
            f"bed_seed={row['bed_seed']}, release_seed={row['release_seed']}, "
            f"observation_time={row['observation_time_s']}"
        )
        lines.append("")
    RUN_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    RUN_QUEUE.write_text("\n".join(lines), encoding="utf-8")
    RUN_QUEUE.chmod(0o755)


def main() -> None:
    """Generate the rescue case manifest and descriptors."""
    plan = pd.read_csv(RESCUE / "rescue_simulation_matrix.csv")
    completed = load_completed_cases()
    manifest = expand_plan(plan, completed)
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUT_TABLE, index=False)
    write_case_descriptors(manifest)
    write_run_queue(manifest)
    print(f"Wrote {OUT_TABLE}")
    print(f"Wrote {RUN_QUEUE}")
    print(manifest["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
