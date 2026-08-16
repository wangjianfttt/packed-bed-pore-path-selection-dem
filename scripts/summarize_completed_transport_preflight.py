#!/usr/bin/env python3
"""Summarize completed-case preflight outputs without creating manuscript evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_FORMAL_CASES = 35


def sha256_file(path: Path) -> str:
    """Return the SHA256 digest of a local file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_verified_artifact(
    case_root: Path, recorded_path: str, expected_sha256: str
) -> Path:
    """Locate a copied artifact by basename and verify its recorded digest."""

    name = Path(recorded_path).name
    candidates = [
        path
        for path in case_root.rglob(name)
        if path.is_file() and sha256_file(path) == expected_sha256
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"expected one SHA-matching {name} below {case_root}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def load_case(marker_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load one preflight-only result and return its row and source record."""

    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "preflight_only":
        raise ValueError(f"unexpected marker status: {marker_path}")
    if marker.get("manuscript_evidence") is not False:
        raise ValueError(f"partial result is not explicitly non-manuscript: {marker_path}")

    case_root = marker_path.parent
    result_path = resolve_verified_artifact(
        case_root, marker["result_path"], marker["result_sha256"]
    )
    result = pd.read_csv(result_path)
    if len(result) != 1:
        raise ValueError(f"expected one result row in {result_path}, found {len(result)}")
    row = result.iloc[0].to_dict()
    if str(row["run_id"]) != str(marker["run_id"]):
        raise ValueError(f"run ID mismatch in {result_path}")

    required_artifacts = {
        "entry_dynamics": (
            "entry_dynamics_summary_path",
            "entry_dynamics_summary_sha256",
        ),
        "stokes_efficiency": (
            "stokes_efficiency_summary_path",
            "stokes_efficiency_summary_sha256",
        ),
        "terminal_mechanism": (
            "terminal_mechanism_summary_path",
            "terminal_mechanism_summary_sha256",
        ),
    }
    resolved: dict[str, Path] = {}
    for label, (path_field, sha_field) in required_artifacts.items():
        recorded_path = marker.get(path_field)
        recorded_sha = marker.get(sha_field)
        if not recorded_path or not recorded_sha:
            raise ValueError(f"incomplete {label} provenance in {marker_path}")
        resolved[label] = resolve_verified_artifact(
            case_root, str(recorded_path), str(recorded_sha)
        )

    entry_payload = json.loads(
        resolved["entry_dynamics"].read_text(encoding="utf-8")
    )
    if list(entry_payload) != [str(marker["run_id"])]:
        raise ValueError(
            f"entry-dynamics run ID mismatch in {resolved['entry_dynamics']}"
        )
    entry = entry_payload[str(marker["run_id"])]
    stokes = json.loads(
        resolved["stokes_efficiency"].read_text(encoding="utf-8")
    )
    if int(stokes.get("particle_count", -1)) != int(row["inserted_count_final"]):
        raise ValueError(
            f"Stokes particle count mismatch in {resolved['stokes_efficiency']}"
        )
    mechanism = json.loads(
        resolved["terminal_mechanism"].read_text(encoding="utf-8")
    )
    if str(mechanism["run_id"]) != str(marker["run_id"]):
        raise ValueError(
            f"mechanism run ID mismatch in {resolved['terminal_mechanism']}"
        )

    selected = {
        "run_id": str(row["run_id"]),
        "df_over_dp": float(row["df_over_dp"]),
        "gas_velocity_m_s": float(row["gas_velocity_m_s"]),
        "bed_seed": int(row["bed_seed"]),
        "release_seed": int(row["release_seed"]),
        "observation_time_s": float(row["observation_time_s"]),
        "inserted_count_final": int(row["inserted_count_final"]),
        "outlet_count_final": int(row["outlet_count_final"]),
        "btc_final": float(row["btc_final"]),
        "retention_final": float(row["retention_final"]),
        "ever_entered_fraction": float(entry["ever_entered_fraction"]),
        "returned_upstream_fraction_of_entered": float(
            entry["returned_upstream_fraction_of_entered"]
        ),
        "median_stokes_transport_efficiency": float(
            stokes["axial_transport_efficiency_vs_unobstructed_stokes"]["median"]
        ),
        "mean_x_final_mm": mechanism.get("mean_x_final_mm"),
        "x99_final_mm": mechanism.get("x99_final_mm"),
        "max_x_final_mm": mechanism.get("max_x_final_mm"),
        "median_sampled_path_over_dp": mechanism.get(
            "median_sampled_path_over_dp"
        ),
        "median_transverse_path_over_dp": mechanism.get(
            "median_transverse_path_over_dp"
        ),
        "median_backward_path_over_dp": mechanism.get(
            "median_backward_path_over_dp"
        ),
    }
    source = {
        "run_id": str(marker["run_id"]),
        "marker": str(marker_path.resolve()),
        "marker_sha256": sha256_file(marker_path),
        "result": str(result_path.resolve()),
        "result_sha256": sha256_file(result_path),
        "entry_dynamics": str(resolved["entry_dynamics"].resolve()),
        "entry_dynamics_sha256": sha256_file(resolved["entry_dynamics"]),
        "stokes_efficiency": str(resolved["stokes_efficiency"].resolve()),
        "stokes_efficiency_sha256": sha256_file(resolved["stokes_efficiency"]),
        "terminal_mechanism": str(resolved["terminal_mechanism"].resolve()),
        "terminal_mechanism_sha256": sha256_file(resolved["terminal_mechanism"]),
    }
    return selected, source


def summarize_repeated_conditions(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Return descriptive ranges for completed conditions with at least three runs."""

    summaries: list[dict[str, Any]] = []
    for (size_ratio, velocity), group in table.groupby(
        ["df_over_dp", "gas_velocity_m_s"], sort=True
    ):
        if len(group) < 3:
            continue
        item: dict[str, Any] = {
            "df_over_dp": float(size_ratio),
            "gas_velocity_m_s": float(velocity),
            "case_count": int(len(group)),
            "bed_seed_count": int(group["bed_seed"].nunique()),
            "release_seed_count": int(group["release_seed"].nunique()),
            "zero_btc_case_count": int((group["btc_final"] == 0.0).sum()),
            "btc_min": float(group["btc_final"].min()),
            "btc_max": float(group["btc_final"].max()),
        }
        for column in ("mean_x_final_mm", "x99_final_mm", "max_x_final_mm"):
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            item[f"{column}_min"] = float(values.min()) if not values.empty else None
            item[f"{column}_max"] = float(values.max()) if not values.empty else None
            item[f"{column}_range"] = (
                float(values.max() - values.min()) if not values.empty else None
            )
        summaries.append(item)
    return summaries


def summarize_cases(cases_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a verified partial table and a non-manuscript summary."""

    markers = sorted(cases_root.glob("*/PREFLIGHT_COMPLETE.json"))
    if not markers:
        raise FileNotFoundError(f"no preflight markers below {cases_root}")
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for marker in markers:
        row, source = load_case(marker)
        rows.append(row)
        sources.append(source)
    table = pd.DataFrame(rows).sort_values("run_id").reset_index(drop=True)
    payload = {
        "schema_version": 1,
        "status": "partial_preflight",
        "manuscript_evidence": False,
        "scope": (
            "descriptive check of completed cases only; the incomplete and "
            "unbalanced subset cannot support formal matrix conclusions"
        ),
        "completed_case_count": int(len(table)),
        "expected_formal_case_count": EXPECTED_FORMAL_CASES,
        "complete_matrix": bool(len(table) == EXPECTED_FORMAL_CASES),
        "nonzero_btc_case_count": int((table["btc_final"] > 0.0).sum()),
        "zero_btc_case_count": int((table["btc_final"] == 0.0).sum()),
        "btc_min": float(table["btc_final"].min()),
        "btc_max": float(table["btc_final"].max()),
        "maximum_outlet_count": int(table["outlet_count_final"].max()),
        "repeated_condition_ranges": summarize_repeated_conditions(table),
        "sources": sources,
    }
    return table, payload


def parse_args() -> argparse.Namespace:
    """Parse command-line paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-root", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Write the partial-case table and provenance-bound JSON summary."""

    args = parse_args()
    table, payload = summarize_cases(args.cases_root.resolve())
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
