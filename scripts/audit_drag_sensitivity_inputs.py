#!/usr/bin/env python3
"""Audit exact source-to-sensitivity input transformations and provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import materialize_finite_re_drag_sensitivity as finite_re  # noqa: E402
import materialize_vector_stokes_drag_sensitivity as vector_stokes  # noqa: E402


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one provenance artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_data_path(text: str, case_dir: Path) -> Path:
    """Resolve the unique packed-bed data path declared by an input."""
    matches = re.findall(r"(?m)^read_data\s+(.+?)\s*$", text)
    if len(matches) != 1:
        raise ValueError("Expected exactly one read_data command.")
    path = Path(matches[0])
    return path if path.is_absolute() else (case_dir / path).resolve()


def expected_input(
    source_text: str,
    source_id: str,
    run_id: str,
    ratio: float,
    velocity: float,
    run_steps: int,
    branch: str,
    rho_g: float,
    mu_g: float,
) -> str:
    """Reconstruct the only permitted source-to-sensitivity text change."""
    transformed = source_text.replace(source_id, run_id)
    transformed, count = re.subn(
        r"(?m)^run\s+\d+\s*$", f"run {run_steps}", transformed, count=1
    )
    if count != 1:
        raise ValueError("Expected one source run command.")
    for suffix in ("all", "type2"):
        transformed, count = re.subn(
            rf"(?m)^write_dump all custom {re.escape(run_id)}_{suffix}_\d+\.dump ",
            f"write_dump all custom {run_id}_{suffix}_{run_steps}.dump ",
            transformed,
            count=1,
        )
        if count != 1:
            raise ValueError(f"Expected one final {suffix} dump command.")
    if branch == "finite_re":
        return finite_re.replace_force_block(
            transformed, ratio * 1.0e-3, velocity, rho_g, mu_g
        )
    if branch == "vector_stokes":
        return vector_stokes.replace_force_block(
            transformed, ratio * 1.0e-3, velocity, mu_g
        )
    raise ValueError(f"Unknown drag-sensitivity branch: {branch}")


def audit_branch(
    project: Path,
    rescue_root: Path,
    manifest_path: Path,
    config: dict[str, object],
    branch: str,
) -> list[dict[str, object]]:
    """Audit three generated cases against their exact source transformations."""
    manifest = pd.read_csv(manifest_path)
    if len(manifest) != 3:
        raise ValueError(f"{branch} manifest has {len(manifest)} cases, expected 3.")
    matched_column = (
        "matched_stokes_run_id" if branch == "finite_re" else "matched_axial_stokes_run_id"
    )
    config_by_source = {str(item["source_run_id"]): item for item in config["cases"]}
    run_steps = int(config["run_steps"])
    rho_g = float(config.get("gas_density_kg_m3", float("nan")))
    mu_g = float(config["gas_viscosity_pa_s"])
    rows: list[dict[str, object]] = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        source_id = str(record[matched_column])
        source_spec = config_by_source.get(source_id)
        if source_spec is None:
            raise ValueError(f"{run_id}: matched source is absent from predeclared config.")
        case_dir = project / str(record["case_dir"])
        source_dir = rescue_root / source_id
        generated_path = case_dir / "in.debris_injection"
        source_path = source_dir / "in.debris_injection"
        generated_text = generated_path.read_text(encoding="utf-8")
        source_text = source_path.read_text(encoding="utf-8")
        if branch == "finite_re":
            finite_re.validate_audited_source_input(source_text, source_id)
        else:
            vector_stokes.validate_audited_source_input(source_text, source_id)
        expected = expected_input(
            source_text,
            source_id,
            run_id,
            float(source_spec["df_over_dp"]),
            float(source_spec["gas_velocity_m_s"]),
            run_steps,
            branch,
            rho_g,
            mu_g,
        )
        source_bed = read_data_path(source_text, source_dir)
        generated_bed = read_data_path(generated_text, case_dir)
        exact_transform = generated_text == expected
        same_bed = source_bed == generated_bed and source_bed.is_file()
        passed = exact_transform and same_bed
        rows.append(
            {
                "branch": branch,
                "run_id": run_id,
                "source_run_id": source_id,
                "source_input_sha256": sha256(source_path),
                "generated_input_sha256": sha256(generated_path),
                "bed_data_path": str(source_bed),
                "bed_data_sha256": sha256(source_bed) if source_bed.is_file() else "",
                "exact_predeclared_text_transform": exact_transform,
                "same_bed_data_path": same_bed,
                "passed": passed,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    """Parse branch manifests, configs, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument("--finite-config", required=True)
    parser.add_argument("--vector-config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the six-case exact-transformation audit."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    rescue = Path(args.rescue_root).resolve()
    finite_config = yaml.safe_load(Path(args.finite_config).read_text(encoding="utf-8"))
    vector_config = yaml.safe_load(Path(args.vector_config).read_text(encoding="utf-8"))
    rows = audit_branch(
        project,
        rescue,
        rescue / "finite_re_drag_sensitivity/finite_re_drag_manifest.csv",
        finite_config,
        "finite_re",
    ) + audit_branch(
        project,
        rescue,
        rescue / "vector_stokes_drag_sensitivity/vector_stokes_drag_manifest.csv",
        vector_config,
        "vector_stokes",
    )
    frame = pd.DataFrame(rows)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = {
        "case_count": len(frame),
        "passed_count": int(frame["passed"].sum()),
        "all_six_drag_sensitivity_inputs_passed": bool(
            len(frame) == 6 and frame["passed"].all()
        ),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_six_drag_sensitivity_inputs_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
