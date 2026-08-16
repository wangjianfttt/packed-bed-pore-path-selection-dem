#!/usr/bin/env python3
"""Match a selected combined model route to its prepared 35-case matrix."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from materialize_combined_model_form_contingency import (
    combined_directory_name,
    drag_model_name,
    normalize_replacements,
    sha256,
)


def verify(route_path: Path, contingency_root: Path) -> dict[str, object]:
    """Verify that a combined route has one complete inactive input matrix."""
    if not route_path.is_file() or route_path.stat().st_size == 0:
        raise FileNotFoundError(route_path)
    route = json.loads(route_path.read_text(encoding="utf-8"))
    if route.get("route") != "combined_model_form_matrix_required":
        raise ValueError("The selected route does not require a combined matrix")
    if route.get("combined_matrix_required") is not True:
        raise ValueError("Combined-route flag is not true")
    replacements = normalize_replacements(list(route.get("required_replacements", [])))
    if int(route.get("replacement_count", -1)) != len(replacements):
        raise ValueError("Route replacement count is inconsistent")

    matrix_dir = contingency_root / combined_directory_name(replacements)
    status_path = matrix_dir / "CONTINGENCY_STATUS.json"
    manifest_path = matrix_dir / "combined_model_form_manifest.csv"
    queue_path = matrix_dir / "run_combined_model_form_queue.sh"
    for path in (status_path, manifest_path, queue_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "prepared_not_launched":
        raise ValueError("Combined contingency is not in prepared-not-launched state")
    if status.get("automatic_solver_launch_authorized") is not False:
        raise ValueError("Combined contingency unexpectedly authorizes automatic launch")
    if tuple(status.get("required_replacements", [])) != replacements:
        raise ValueError("Prepared replacement set does not match selected route")
    if int(status.get("case_count", -1)) != 35:
        raise ValueError("Prepared combined matrix does not contain 35 cases")

    manifest = pd.read_csv(manifest_path)
    required = {
        "run_id",
        "case_dir",
        "run_steps",
        "drag_model",
        "bed_model",
        "required_replacements",
        "matched_axial_stokes_frozen_run_id",
        "source_input_sha256",
        "source_config_sha256",
        "activation_status",
    }
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Combined manifest is missing columns: {sorted(missing)}")
    if len(manifest) != 35 or manifest["run_id"].duplicated().any():
        raise ValueError("Combined manifest does not contain 35 unique cases")
    if manifest["matched_axial_stokes_frozen_run_id"].nunique() != 35:
        raise ValueError("Combined manifest does not preserve 35 unique source cases")
    expected_joined = ";".join(replacements)
    if set(manifest["required_replacements"].astype(str)) != {expected_joined}:
        raise ValueError("Combined manifest replacement labels do not match the route")
    if set(manifest["activation_status"].astype(str)) != {"prepared_not_launched"}:
        raise ValueError("One or more combined cases are not marked inactive")
    if set(manifest["drag_model"].astype(str)) != {drag_model_name(replacements)}:
        raise ValueError("Combined manifest drag model does not match the route")
    expected_bed = (
        "dynamic_contacting_bed"
        if "dynamic_bed" in replacements
        else "frozen_bed_matrix"
    )
    if set(manifest["bed_model"].astype(str)) != {expected_bed}:
        raise ValueError("Combined manifest bed model does not match the route")

    for record in manifest.to_dict("records"):
        case_dir = matrix_dir / str(record["run_id"])
        input_path = case_dir / "in.debris_injection"
        config_path = case_dir / "debris.yaml"
        run_path = case_dir / "run.sh"
        for path in (input_path, config_path, run_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        text = input_path.read_text(encoding="utf-8")
        run_steps = int(record["run_steps"])
        run_id = str(record["run_id"])
        if f"run {run_steps}" not in text:
            raise ValueError(f"Run duration mismatch in {run_id}")
        for suffix in ("all", "type2"):
            if f"{run_id}_{suffix}_{run_steps}.dump" not in text:
                raise ValueError(f"Terminal {suffix} dump mismatch in {run_id}")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config.get("drag_model") != drag_model_name(replacements):
            raise ValueError(f"Config drag model mismatch in {run_id}")
        if config.get("bed_model") != expected_bed:
            raise ValueError(f"Config bed model mismatch in {run_id}")
        if tuple(config.get("notes", {}).get("required_replacements", [])) != replacements:
            raise ValueError(f"Config replacement provenance mismatch in {run_id}")

    return {
        "schema_version": 1,
        "status": "prepared_not_launched",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_route": str(route.get("route")),
        "required_replacements": list(replacements),
        "case_count": len(manifest),
        "combined_matrix_dir": str(matrix_dir.resolve()),
        "route_path": str(route_path.resolve()),
        "route_sha256": sha256(route_path),
        "status_sha256": sha256(status_path),
        "manifest_sha256": sha256(manifest_path),
        "queue_sha256": sha256(queue_path),
        "automatic_solver_launch_authorized": False,
        "next_action": (
            "Review the selected combined model and explicitly launch its monitored "
            "queue; this verification does not start LIGGGHTS."
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse selected-route, contingency-root, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True)
    parser.add_argument("--contingency-root", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Verify and atomically record the selected inactive combined matrix."""
    args = parse_args()
    result = verify(
        Path(args.route).resolve(), Path(args.contingency_root).resolve()
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
