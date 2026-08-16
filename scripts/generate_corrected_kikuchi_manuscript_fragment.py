#!/usr/bin/env python3
"""Generate the corrected Kikuchi main-text fragment from staged evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_STATUS = "complete_bounded_disagreement"


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_staged_evidence(
    evidence_dir: Path,
) -> tuple[pd.Series, dict[str, Any], dict[str, Any]]:
    """Verify staged files and return metrics, stability, and route records."""

    record_path = evidence_dir / "kikuchi_corrected_evidence_staging.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"Missing corrected-evidence staging record: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != EXPECTED_STATUS:
        raise ValueError("Corrected Kikuchi evidence is not a bounded completed comparison")
    for name, expected in record.get("staged_sha256", {}).items():
        path = evidence_dir / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Staged corrected-evidence hash mismatch: {name}")

    metrics = pd.read_csv(evidence_dir / "published_dispersion_validation_metrics.csv")
    if len(metrics) != 1:
        raise ValueError("Corrected Kikuchi evidence must contain one selected run")
    stability = json.loads(
        (evidence_dir / "kikuchi_profile_stability.json").read_text(encoding="utf-8")
    )
    route = json.loads(
        (evidence_dir / "kikuchi_corrected_route.json").read_text(encoding="utf-8")
    )
    row = metrics.iloc[0]
    if not (
        bool(row["corrected_evidence_verified"])
        and bool(row["profile_stability_passed"])
        and not bool(row["experiment_shape_agreement_passed"])
        and stability.get("profile_stability_passed") is True
        and stability.get("experiment_shape_agreement_passed") is False
        and stability.get("profile_based_parameter_tuning_allowed") is False
    ):
        raise ValueError("Staged corrected Kikuchi interpretation is internally inconsistent")
    if not (
        route.get("status") == "complete"
        and route.get("route") == "stop_parameter_matrix_and_report_bounded_disagreement"
        and route.get("external_profile_evidence_status")
        == "stable_bounded_disagreement"
        and route.get("external_profile_validation_supported") is False
        and route.get("profile_based_parameter_tuning_used") is False
        and route.get("source_terminal_collection_fraction_reported") is False
        and route.get("absolute_crossing_fraction_is_source_validation_target") is False
    ):
        raise ValueError("Staged corrected Kikuchi route is not the selected bounded comparison")
    return row, stability, route


def load_bootstrap_evidence(
    evidence_dir: Path,
    crossed_count: int,
) -> dict[str, Any]:
    """Load the conditional particle-bootstrap interval used in the text."""

    path = evidence_dir / "preliminary_single_case_radial_shape_bootstrap.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Kikuchi bootstrap evidence: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    mean_radius = record.get("intervals", {}).get("mean_radius_mm", {})
    lower = float(mean_radius.get("ci95_lower", float("nan")))
    upper = float(mean_radius.get("ci95_upper", float("nan")))
    if not (
        record.get("status") == "complete"
        and record.get("crossed_particles") == crossed_count
        and int(record.get("resamples", 0)) >= 1000
        and "conditional on particles already collected"
        in str(record.get("interpretation_scope", ""))
        and lower < upper
    ):
        raise ValueError("Kikuchi conditional bootstrap evidence is incomplete")
    return record


def load_digitization_robustness(evidence_dir: Path) -> dict[str, Any]:
    """Load the conservative marker-digitization NRMSE bound."""

    path = evidence_dir / "kikuchi_digitization_robustness.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Kikuchi digitization bound: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    lower = float(record.get("conservative_nrmse_lower_bound", float("nan")))
    limit = float(record.get("acceptance_limit_nrmse", float("nan")))
    if not (
        record.get("status")
        == "complete_conservative_digitization_robustness_bound"
        and record.get("point_count") == 9
        and record.get(
            "amplitude_acceptance_impossible_within_digitization_boxes"
        )
        is True
        and lower > limit == 0.20
        and "digitization resolution only"
        in str(record.get("interpretation_boundary", ""))
    ):
        raise ValueError("Kikuchi digitization-robustness evidence is incomplete")
    return record


def format_macros(
    row: pd.Series,
    stability: dict[str, Any],
    bootstrap: dict[str, Any],
    digitization: dict[str, Any],
) -> str:
    """Format reproducible LaTeX macros used by the corrected comparison text."""

    drift = stability["profile_drift"]
    mean_radius_interval = bootstrap["intervals"]["mean_radius_mm"]
    values = {
        "RescueBenchmarkNRMSE": f"{float(row['rmse_normalized_by_experimental_range']):.4f}",
        "RescueBenchmarkCorrelation": f"{float(row['correlation']):.4f}",
        "RescueBenchmarkCrossingFraction": f"{float(row['crossing_fraction']):.4f}",
        "RescueBenchmarkCrossedCount": f"{int(row['crossed_count'])}",
        "RescueBenchmarkInsertedCount": f"{int(row['inserted_final'])}",
        "RescueBenchmarkPostFeedTime": f"{float(row['post_feed_observation_time_s']):.4f}",
        "RescueBenchmarkRadialTotalVariation": f"{float(row['radial_total_variation_distance']):.4f}",
        "RescueBenchmarkRadialWassersteinMM": f"{1000.0 * float(row['radial_wasserstein_distance_m']):.4f}",
        "RescueBenchmarkPresentMeanRadiusMM": f"{float(row['collected_mean_radius_mm']):.3f}",
        "RescueBenchmarkExperimentalMeanRadiusMM": f"{float(row['experimental_mean_radius_mm']):.3f}",
        "RescueBenchmarkPublishedMeanRadiusMM": f"{float(row['published_calculation_mean_radius_mm']):.3f}",
        "RescueBenchmarkPublishedNRMSE": f"{float(row['published_calculation_vs_experiment_rmse_normalized_by_experimental_range']):.4f}",
        "RescueBenchmarkProfileDriftTV": f"{float(drift['total_variation_distance']):.4f}",
        "RescueBenchmarkProfileDriftWassersteinMM": f"{float(drift['wasserstein_distance_mm']):.3f}",
        "RescueBenchmarkProfileDriftMeanRadiusMM": f"{float(drift['mean_radius_change_mm']):.3f}",
        "RescueBenchmarkBootstrapResamples": f"{int(bootstrap['resamples'])}",
        "RescueBenchmarkMeanRadiusCILowerMM": f"{float(mean_radius_interval['ci95_lower']):.3f}",
        "RescueBenchmarkMeanRadiusCIUpperMM": f"{float(mean_radius_interval['ci95_upper']):.3f}",
        "RescueBenchmarkDigitizationLowerNRMSE": (
            f"{float(digitization['conservative_nrmse_lower_bound']):.4f}"
        ),
    }
    return "\n".join(
        rf"\providecommand{{\{name}}}{{{value}}}" for name, value in values.items()
    )


def load_repeatability_evidence(path: Path) -> dict[str, Any]:
    """Verify the same-seed rerun record used by the repeatability paragraph."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing Kikuchi repeatability evidence: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    files = record.get("files")
    scientific_files = [
        item for item in files or []
        if Path(str(item.get("source", ""))).name
        != "KIKUCHI_ROLLING_STAGE1_COMPLETE.json"
    ]
    if not (
        record.get("status")
        == "duplicate_scientific_outputs_identical_metadata_extended"
        and record.get("terminal_sources_fresh") is True
        and record.get("scientific_artifacts_identical") is True
        and record.get("completion_record_semantically_consistent") is True
        and record.get("duplicate_scientific_result_reproduced") is True
        and len(scientific_files) >= 5
        and all(item.get("identical") is True for item in scientific_files)
    ):
        raise ValueError("Kikuchi same-seed repeatability evidence is incomplete")
    return record


def build_fragment(
    row: pd.Series,
    stability: dict[str, Any],
    bootstrap: dict[str, Any],
    digitization: dict[str, Any],
    figure_path: str,
) -> str:
    """Build the publication-ready LaTeX subsection for the corrected comparison."""

    macros = format_macros(row, stability, bootstrap, digitization)
    return rf"""% Generated from hash-verified corrected Kikuchi evidence. Do not edit values manually.
{macros}

\subsection{{Finite-window comparison with a packed-bed dispersion experiment}}

The independent comparison reproduced the gravity-fed alumina system of
Kikuchi et al. using the published equation-form rolling resistance,
$M_r=(3/8)\alpha bF_n$, with $\alpha=0.1$. The implemented torque passed an
isolated single-contact calculation to a relative error of
$1.22\times10^{{-14}}$. A dynamically evolving, mechanically settled bed was
used because the source experiment did not impose a frozen granular skeleton.
No contact coefficient is adjusted against the experimental curve. No transport
parameter is fitted to the digitized radial profile.

A second complete execution used the same input files, random seed, binary and
settled bed to test computational repeatability. Its terminal particle dump,
restart state, radial-profile metrics, particle-ID first-passage events and
profile-stability record were byte-identical to those from the first execution.
The newer completion record differed only by an added bed-integrity digest; all
fields shared by the two records were unchanged. This deterministic same-seed
rerun tests reproducibility of the implemented numerical workflow. It is not an
additional packing realization and does not establish experimental validity.

The previously generated 3,000-particle trajectory is excluded from this
comparison because it used a constant-direction-torque rolling model that is
not equivalent to Eq.~\eqref{{eq:kikuchi-rolling}}. Its apparent radial agreement
and absolute crossing fraction are therefore retained only as diagnostic output
and are not reported as validation evidence.

During the prescribed finite observation interval,
\RescueBenchmarkCrossedCount{{}} of \RescueBenchmarkInsertedCount{{}} supplied
particles crossed the open lower collection plane. The corresponding present-run
crossing fraction was \RescueBenchmarkCrossingFraction{{}} after
\SI{{\RescueBenchmarkPostFeedTime}}{{s}} of post-feed observation. This value is
reported only to close the present particle balance. The source article does not
report an absolute terminal collection fraction or a post-feed observation
duration, so the value is not compared with an experimental recovery fraction.

The collection-conditional radial profile was temporally stable. Comparing the
last 20\% of first-passage events with the complete profile gave a total-variation
drift of \RescueBenchmarkProfileDriftTV{{}}, a radial Wasserstein distance of
\SI{{\RescueBenchmarkProfileDriftWassersteinMM}}{{mm}}, and a mean-radius shift of
\SI{{\RescueBenchmarkProfileDriftMeanRadiusMM}}{{mm}}. These values were below
the limits specified before comparison: 0.03, \SI{{1}}{{mm}}, and
\SI{{1}}{{mm}}, respectively.
The experimental comparison therefore reflects a converged radial shape rather
than an early transient or an insufficient number of collected particles.

The present collection-conditional radial-profile shape was highly correlated
with the experiment across collection radii, with a Pearson correlation of
\RescueBenchmarkCorrelation{{}}. Its
range-normalized RMSE was nevertheless \RescueBenchmarkNRMSE{{}}, exceeding the
acceptance limit of 0.20 specified before comparison. The present calculation
remained above that limit even under a deliberately favourable digitization
bound: allowing every experimental marker to move independently anywhere
within its declared pixel interval, while independently maximizing the
experimental normalization range, gave a rigorous lower bound of
\RescueBenchmarkDigitizationLowerNRMSE{{}}. This bound concerns marker-centre
digitization resolution only, not experimental or model-form uncertainty.
The present calculation was more strongly
concentrated near the tube centre than the experiment. Its mean collection radius
was \SI{{\RescueBenchmarkPresentMeanRadiusMM}}{{mm}}, compared with
\SI{{\RescueBenchmarkExperimentalMeanRadiusMM}}{{mm}} experimentally and
\SI{{\RescueBenchmarkPublishedMeanRadiusMM}}{{mm}} in the published DEM result.
Conditional on the particles collected within the finite observation window,
\RescueBenchmarkBootstrapResamples{{}} particle-bootstrap resamples gave a
95\% interval of
\SI{{\RescueBenchmarkMeanRadiusCILowerMM}}{{mm}}--
\SI{{\RescueBenchmarkMeanRadiusCIUpperMM}}{{mm}} for the present mean radius.
This interval excludes the experimental mean, so the centre-concentrated
amplitude difference is not explained by finite sampling of the collected
particles alone. The interval does not impute particles that had not crossed
the collection plane by the end of observation.
The corresponding published-DEM range-normalized RMSE was
\RescueBenchmarkPublishedNRMSE{{}}. Thus, high profile-shape correlation does
not establish quantitative agreement: the present equation-form contact model
did not reproduce the profile amplitude within the specified tolerance.

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.96\textwidth]{{{figure_path}}}
\caption{{Corrected gravity-fed packed-bed comparison. (a) Collection-conditional
radial profiles from the experiment, the published DEM calculation, and the
present DEM calculation. (b) Area-weighted radial cumulative distributions.
(c) Terminal profile drifts normalized by the specified stability limits.
(d) Present-run cumulative particle-ID first-passage history.}}
\label{{fig:corrected-kikuchi-comparison}}
\end{{figure*}}

The analytical force, contact and voxel calculations passed their numerical
tests. The single-orifice comparison reproduced the ensemble
passage time scale, but its release-position ordering was weak. The Kikuchi
comparison had high radial-profile shape correlation, but did not meet the
specified profile-amplitude criterion. These component results support controlled
relative first-passage and structural comparisons. They do not validate the
absolute gas-swept $\mathit{{BTC}}$ magnitude, recovery or pressure drop.
"""


def generate(
    evidence_dir: Path,
    repeatability_evidence: Path,
    out: Path,
    figure_path: str,
) -> dict[str, Any]:
    """Verify evidence and write the corrected main-text fragment."""

    row, stability, route = load_staged_evidence(evidence_dir)
    bootstrap = load_bootstrap_evidence(evidence_dir, int(row["crossed_count"]))
    digitization = load_digitization_robustness(evidence_dir)
    repeatability = load_repeatability_evidence(repeatability_evidence)
    text = build_fragment(
        row,
        stability,
        bootstrap,
        digitization,
        figure_path,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    result = {
        "status": EXPECTED_STATUS,
        "out": str(out.resolve()),
        "out_sha256": sha256(out),
        "source_staging_record_sha256": sha256(
            evidence_dir / "kikuchi_corrected_evidence_staging.json"
        ),
        "repeatability_evidence_sha256": sha256(repeatability_evidence),
        "bootstrap_evidence_sha256": sha256(
            evidence_dir / "preliminary_single_case_radial_shape_bootstrap.json"
        ),
        "digitization_robustness_sha256": sha256(
            evidence_dir / "kikuchi_digitization_robustness.json"
        ),
        "repeatability_status": repeatability["status"],
        "bootstrap_resamples": int(bootstrap["resamples"]),
        "mean_radius_ci95_mm": [
            float(bootstrap["intervals"]["mean_radius_mm"]["ci95_lower"]),
            float(bootstrap["intervals"]["mean_radius_mm"]["ci95_upper"]),
        ],
        "conservative_digitization_nrmse_lower_bound": float(
            digitization["conservative_nrmse_lower_bound"]
        ),
        "nrmse": float(row["rmse_normalized_by_experimental_range"]),
        "correlation": float(row["correlation"]),
        "experiment_shape_agreement_passed": False,
        "selected_route": route["route"],
        "external_profile_evidence_status": route[
            "external_profile_evidence_status"
        ],
    }
    provenance = out.with_suffix(".json")
    provenance.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--repeatability-evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure-path", required=True)
    return parser.parse_args()


def main() -> None:
    """Generate the corrected Kikuchi manuscript fragment."""

    args = parse_args()
    result = generate(
        args.evidence_dir.resolve(),
        args.repeatability_evidence.resolve(),
        args.out.resolve(),
        args.figure_path,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
