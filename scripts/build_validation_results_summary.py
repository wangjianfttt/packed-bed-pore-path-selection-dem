#!/usr/bin/env python3
"""Build a source-grounded quantitative validation summary for Paper 1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


PUBLIC_COLUMNS = (
    "component",
    "evidence",
    "quantitative_outcome",
    "result",
    "supported_scope",
    "remaining_boundary",
)
PACKED_BED_NORMALIZED_RMSE_LIMIT = 0.20


def parse_args() -> argparse.Namespace:
    """Parse the rescue root and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rescue-root",
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--manuscript-tex",
        help="Optional self-contained submission-source copy of the LaTeX table",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latex_escape(value: str) -> str:
    """Escape plain text for a LaTeX table cell while retaining math fragments."""
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    return value


def scientific_latex(value: float, significant_digits: int = 3) -> str:
    """Format one finite value as a LaTeX scientific-notation expression."""
    if not math.isfinite(value):
        raise ValueError("Cannot format a non-finite validation value")
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / (10**exponent)
    decimals = max(0, significant_digits - 1)
    return f"{mantissa:.{decimals}f}\\times10^{{{exponent}}}"


def public_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Remove LaTeX-only render fields from the machine-readable table."""
    return [{name: row[name] for name in PUBLIC_COLUMNS} for row in rows]


def build_rows(root: Path) -> tuple[list[dict[str, str]], dict[str, Path]]:
    """Read authoritative outputs and return six validation-summary rows."""
    sources = {
        "orthogonal_drag_gravity": (
            root
            / "results/validation/single_particle_orthogonal_forces_metrics.json"
        ),
        "hertz_collision": (
            root
            / "results/validation/fine_bed_collision_limitforce_calibrated"
            / "dt5p0em10/collision_metrics.json"
        ),
        "voxel_geometry": (
            root
            / "results/production/voxel_geometry_validation"
            / "voxel_geometry_validation.json"
        ),
        "independent_beds": (
            root
            / "results/production/bed_realizations_stage2"
            / "independent_bed_structure_metrics.csv"
        ),
        "single_orifice": (
            root
            / "results/production/siahaan2020_single_orifice"
            / "siahaan2020_validation_summary.json"
        ),
        "single_orifice_position_response": (
            root
            / "results/production/siahaan2020_single_orifice"
            / "siahaan2020_position_response.json"
        ),
        "packed_bed_dispersion": (
            root
            / "results/production/published_benchmark"
            / "published_dispersion_validation_metrics.csv"
        ),
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    orthogonal = json.loads(
        sources["orthogonal_drag_gravity"].read_text(encoding="utf-8")
    )
    collision = json.loads(
        sources["hertz_collision"].read_text(encoding="utf-8")
    )
    voxel = json.loads(sources["voxel_geometry"].read_text(encoding="utf-8"))
    beds = pd.read_csv(sources["independent_beds"])
    orifice = json.loads(
        sources["single_orifice"].read_text(encoding="utf-8")
    )
    position_response = json.loads(
        sources["single_orifice_position_response"].read_text(encoding="utf-8")
    )
    dispersion = pd.read_csv(sources["packed_bed_dispersion"])
    if len(dispersion) != 1:
        raise ValueError("Expected one selected packed-bed dispersion row")
    dispersion_row = dispersion.iloc[0]

    max_force_rmse = max(
        float(orthogonal[key])
        for key in (
            "vx_normalized_rmse",
            "vz_normalized_rmse",
            "x_normalized_rmse",
            "z_normalized_rmse",
        )
    )
    if orthogonal.get("passed") is not True:
        raise ValueError("Orthogonal drag-gravity verification did not pass")
    if voxel.get("all_predeclared_checks_passed") is not True:
        raise ValueError("Voxel geometry verification did not pass")
    if len(beds) != 3 or beds["coordinate_sha256"].nunique() != 3:
        raise ValueError("Independent-bed evidence is incomplete")
    reference = orifice["predefined_reference_group"]["metrics"]
    if (
        position_response.get("status") != "complete"
        or len(position_response.get("release_positions", [])) != 6
    ):
        raise ValueError("Single-orifice position-response evidence is incomplete")
    experiment_position = position_response["experiment"]
    present_position = position_response["present_dem"]
    if not math.isclose(
        float(present_position["mean_s"]),
        float(reference["predicted_mean_s"]),
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError(
            "Single-orifice position response disagrees with the selected mean"
        )
    if str(dispersion_row["status"]) != "complete":
        raise ValueError("Packed-bed dispersion comparison is incomplete")
    if not bool(dispersion_row["profile_stability_passed"]):
        raise ValueError("Packed-bed radial profile is not temporally stable")

    rows = [
        {
            "component": "Drag and gravity integration",
            "evidence": "Analytical single-particle histories",
            "quantitative_outcome": (
                f"maximum normalized RMSE = {max_force_rmse:.3g}"
            ),
            "latex_component": "Drag and gravity integration",
            "latex_quantitative_outcome": (
                "maximum normalized RMSE "
                f"$={scientific_latex(max_force_rmse)}$"
            ),
            "result": "Passed numerical verification",
            "supported_scope": "Prescribed force direction, integration and scale identity",
            "remaining_boundary": "No resolved pore-scale gas field",
            "latex_remaining_boundary": "No resolved pore-scale gas field",
        },
        {
            "component": "Hertz contact at 90 GPa",
            "evidence": "Disparate-size head-on collision",
            "quantitative_outcome": (
                f"e_n = {float(collision['measured_restitution']):.6f} "
                f"for target {float(collision['target_restitution']):.1f}"
            ),
            "latex_component": "Hertz contact at \\SI{90}{GPa}",
            "latex_quantitative_outcome": (
                f"$e_n={float(collision['measured_restitution']):.6f}$ "
                "for target "
                f"$e_n={float(collision['target_restitution']):.1f}$"
            ),
            "result": "Passed numerical verification",
            "supported_scope": "Selected dry normal-contact response and time step",
            "remaining_boundary": "No cohesion, wear or roughness calibration",
            "latex_remaining_boundary": "No cohesion, wear or roughness calibration",
        },
        {
            "component": "Numerical-CT voxelization",
            "evidence": "Analytical sphere and overlap-union geometry",
            "quantitative_outcome": (
                "maximum volume error = "
                f"{100.0 * float(voxel['maximum_absolute_relative_error_at_50um']):.4f}% "
                "at 50 um and "
                f"{100.0 * float(voxel['maximum_absolute_relative_error_at_25um']):.4f}% "
                "at 25 um"
            ),
            "latex_component": "Numerical-CT voxelization",
            "latex_quantitative_outcome": (
                "maximum volume error "
                f"$={100.0 * float(voxel['maximum_absolute_relative_error_at_50um']):.4f}\\%$ "
                "at \\SI{50}{\\micro m} and "
                f"${100.0 * float(voxel['maximum_absolute_relative_error_at_25um']):.4f}\\%$ "
                "at \\SI{25}{\\micro m}"
            ),
            "result": "Passed numerical verification",
            "supported_scope": "Sphere rasterization and union-volume handling",
            "remaining_boundary": "No experimental CT segmentation comparison",
            "latex_remaining_boundary": "No experimental CT segmentation comparison",
        },
        {
            "component": "Independent packed beds",
            "evidence": "Three independently generated 10,000-particle beds",
            "quantitative_outcome": (
                "packing fraction = "
                f"{beds['packing_fraction_occupied_height'].min():.5f}--"
                f"{beds['packing_fraction_occupied_height'].max():.5f}; "
                "near-contact coordination = "
                f"{beds['near_contact_coordination_estimate_1pct'].min():.4f}--"
                f"{beds['near_contact_coordination_estimate_1pct'].max():.4f}"
            ),
            "latex_component": "Independent packed beds",
            "latex_quantitative_outcome": (
                "packing fraction "
                f"$={beds['packing_fraction_occupied_height'].min():.5f}$--"
                f"${beds['packing_fraction_occupied_height'].max():.5f}$; "
                "near-contact coordination "
                f"$={beds['near_contact_coordination_estimate_1pct'].min():.4f}$--"
                f"${beds['near_contact_coordination_estimate_1pct'].max():.4f}$"
            ),
            "result": "Consistent bulk statistics",
            "supported_scope": "Dense-bed preparation and structural repeatability",
            "remaining_boundary": "Not an experimental packing realization",
            "latex_remaining_boundary": "Not an experimental packing realization",
        },
        {
            "component": "Single pore-throat passage",
            "evidence": "Six-position Siahaan et al. experiment",
            "quantitative_outcome": (
                f"mean error = {float(reference['mean_relative_error_percent']):.2f}%; "
                f"RMSE = {float(reference['rmse_s']):.4f} s; "
                f"position r = {float(reference['pearson_r']):.3f}; "
                "present/experimental position ranges = "
                f"{float(present_position['position_range_s']):.5f}/"
                f"{float(experiment_position['position_range_s']):.3f} s"
            ),
            "latex_component": "Single pore-throat passage",
            "latex_quantitative_outcome": (
                "mean error "
                f"$={float(reference['mean_relative_error_percent']):.2f}\\%$; "
                f"RMSE $=\\SI{{{float(reference['rmse_s']):.4f}}}{{s}}$; "
                f"position $r={float(reference['pearson_r']):.3f}$; "
                "position ranges "
                f"$={float(present_position['position_range_s']):.5f}/"
                f"{float(experiment_position['position_range_s']):.3f}$~s"
            ),
            "result": "Mean time scale reproduced; local ordering weak",
            "supported_scope": "Ensemble gravity/contact passage time scale",
            "remaining_boundary": "Local position ordering and gas-swept BTC remain unvalidated",
            "latex_remaining_boundary": (
                "Local position ordering and gas-swept \\BTC{} "
                "remain unvalidated"
            ),
        },
        {
            "component": "Packed-bed radial dispersion",
            "evidence": "Kikuchi et al. gravity-fed cold model",
            "quantitative_outcome": (
                f"r = {float(dispersion_row['correlation']):.4f}; "
                "range-normalized RMSE = "
                f"{float(dispersion_row['rmse_normalized_by_experimental_range']):.4f} "
                f"versus {PACKED_BED_NORMALIZED_RMSE_LIMIT:.2f} acceptance limit"
            ),
            "latex_component": "Packed-bed radial dispersion",
            "latex_quantitative_outcome": (
                f"$r={float(dispersion_row['correlation']):.4f}$; "
                "range-normalized RMSE "
                f"$={float(dispersion_row['rmse_normalized_by_experimental_range']):.4f}$ "
                "versus the "
                f"{PACKED_BED_NORMALIZED_RMSE_LIMIT:.2f} acceptance limit"
            ),
            "result": "High profile-shape correlation; amplitude criterion not met",
            "supported_scope": (
                "Collection-conditional radial-profile shape correlation"
            ),
            "remaining_boundary": "Profile amplitude, absolute recovery and gas-solid coupling",
            "latex_remaining_boundary": (
                "Profile amplitude, absolute recovery and gas--solid coupling"
            ),
        },
    ]
    return rows, sources


def build_headline_metrics(root: Path) -> dict[str, dict[str, float | bool]]:
    """Return numeric external-comparison fields used outside the summary table."""

    orifice_path = (
        root
        / "results/production/siahaan2020_single_orifice"
        / "siahaan2020_validation_summary.json"
    )
    dispersion_path = (
        root
        / "results/production/published_benchmark"
        / "published_dispersion_validation_metrics.csv"
    )
    orifice = json.loads(orifice_path.read_text(encoding="utf-8"))
    reference = orifice["predefined_reference_group"]["metrics"]
    dispersion = pd.read_csv(dispersion_path)
    if len(dispersion) != 1:
        raise ValueError("Expected one selected packed-bed dispersion row")
    row = dispersion.iloc[0]
    if str(row["status"]) != "complete" or not bool(row["profile_stability_passed"]):
        raise ValueError("Packed-bed dispersion headline metrics are not terminal")
    normalized_rmse = float(row["rmse_normalized_by_experimental_range"])
    criterion_met = normalized_rmse <= PACKED_BED_NORMALIZED_RMSE_LIMIT
    source_decision = bool(row["experiment_shape_agreement_passed"])
    if source_decision != criterion_met:
        raise ValueError(
            "Packed-bed amplitude decision disagrees with normalized RMSE limit"
        )
    return {
        "single_orifice": {
            "predicted_mean_s": float(reference["predicted_mean_s"]),
            "observed_mean_s": float(reference["observed_mean_s"]),
            "rmse_s": float(reference["rmse_s"]),
            "position_pearson_r": float(reference["pearson_r"]),
        },
        "packed_bed_dispersion": {
            "correlation": float(row["correlation"]),
            "range_normalized_rmse": normalized_rmse,
            "range_normalized_rmse_limit": PACKED_BED_NORMALIZED_RMSE_LIMIT,
            "amplitude_criterion_met": criterion_met,
        },
    }


def render_latex(rows: list[dict[str, str]]) -> str:
    """Render a compact Results table from validation-summary rows."""
    body = []
    for row in rows:
        body.append(
            "{} & {} & {} & {} \\\\".format(
                row["latex_component"],
                row["latex_quantitative_outcome"],
                latex_escape(row["result"]),
                row["latex_remaining_boundary"],
            )
        )
    return (
        "% Generated from source validation outputs. Do not edit values manually.\n"
        "\\begin{table*}[!htbp]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Quantitative outcome and interpretation boundary of the "
        "completed numerical and external component checks.}\n"
        "\\label{tab:validation-results-summary}\n"
        "\\begin{tabular}{L{0.17\\textwidth}L{0.30\\textwidth}"
        "L{0.22\\textwidth}L{0.22\\textwidth}}\n"
        "\\toprule\n"
        "Component & Quantitative outcome & Result & Remaining boundary \\\\\n"
        "\\midrule\n"
        + "\n".join(body)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table*}\n"
    )


def main() -> int:
    """Build CSV, JSON provenance and LaTeX validation summary."""
    args = parse_args()
    root = Path(args.rescue_root).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows, sources = build_rows(root)
    headline_metrics = build_headline_metrics(root)
    rows_for_output = public_rows(rows)
    pd.DataFrame(rows_for_output).to_csv(
        out / "validation_results_summary.csv", index=False
    )
    latex = render_latex(rows)
    (out / "main_validation_results_summary.tex").write_text(
        latex, encoding="utf-8"
    )
    if args.manuscript_tex:
        manuscript_tex = Path(args.manuscript_tex).resolve()
        manuscript_tex.parent.mkdir(parents=True, exist_ok=True)
        manuscript_tex.write_text(latex, encoding="utf-8")
    metadata: dict[str, Any] = {
        "schema_version": 2,
        "status": "complete_quantitative_validation_summary",
        "row_count": len(rows),
        "rendered_table_sha256": hashlib.sha256(
            latex.encode("utf-8")
        ).hexdigest(),
        "public_rows_sha256": hashlib.sha256(
            json.dumps(
                rows_for_output, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
        "source_sha256": {
            label: {"path": str(path), "sha256": sha256(path)}
            for label, path in sources.items()
        },
        "headline_metrics": headline_metrics,
        "interpretation": (
            "Component-level evidence only. No row validates absolute "
            "gas-swept BTC, pressure drop, or resolved gas-solid coupling."
        ),
    }
    (out / "validation_results_summary.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(rows_for_output).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
