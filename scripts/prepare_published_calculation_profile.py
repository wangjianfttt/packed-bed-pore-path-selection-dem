#!/usr/bin/env python3
"""Convert audited Kikuchi-2015 calculation-marker pixels to plot values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SOURCE_DOI = "10.2355/isijinternational.55.1313"
SOURCE_PUBLISHER_PDF_SHA256 = (
    "f50547be73b3dc87efa0c9c2bd762827e2ff8a306259dcc6a7db483cf55319d7"
)
AXIS_TOP_PX = 97.0
AXIS_BOTTOM_PX = 536.0
AXIS_TOP_VALUE = 5.0
AXIS_BOTTOM_VALUE = 0.0


def parse_args() -> argparse.Namespace:
    """Parse digitization source and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", required=True, help="Audited open-square pixel CSV.")
    parser.add_argument("--out", required=True, help="Converted calculation-profile CSV.")
    parser.add_argument("--metadata", required=True, help="Digitization metadata JSON.")
    return parser.parse_args()


def pixel_to_collection_ratio(y_pixel: pd.Series) -> pd.Series:
    """Map vertical image pixels to the published collection-ratio axis."""
    scale = (AXIS_TOP_VALUE - AXIS_BOTTOM_VALUE) / (
        AXIS_BOTTOM_PX - AXIS_TOP_PX
    )
    return AXIS_BOTTOM_VALUE + (AXIS_BOTTOM_PX - y_pixel.astype(float)) * scale


def convert_pixels(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert calculation marker centers and digitization tolerances."""
    required = {
        "radius_mm",
        "calculation_center_x_px",
        "calculation_center_y_px",
        "digitization_tolerance_px",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing calculation digitization columns: {sorted(missing)}")
    output = frame.copy()
    output["published_calculation_collection_ratio"] = pixel_to_collection_ratio(
        output["calculation_center_y_px"]
    )
    scale = (AXIS_TOP_VALUE - AXIS_BOTTOM_VALUE) / (
        AXIS_BOTTOM_PX - AXIS_TOP_PX
    )
    output["digitization_tolerance_collection_ratio"] = (
        output["digitization_tolerance_px"].astype(float) * scale
    )
    radii = output["radius_mm"].astype(float)
    values = output["published_calculation_collection_ratio"].astype(float)
    if not radii.is_monotonic_increasing or radii.duplicated().any():
        raise ValueError("Calculation radii must be unique and strictly increasing.")
    if not values.between(0.0, 5.0).all():
        raise ValueError("Digitized calculation values fall outside the plot axes.")
    if not values.is_monotonic_decreasing:
        raise ValueError("The traced calculation profile must decrease with radius.")
    return output


def build_metadata(source: Path, output: pd.DataFrame) -> dict[str, object]:
    """Build source and series-identity metadata for the calculation curve."""
    return {
        "source_doi": SOURCE_DOI,
        "source_authors": "Kikuchi, Kon, Ueda, Natsui, Inoue, and Ariyama",
        "source_title": (
            "Analysis of Powder Motion in a Packed Bed of Blast Furnace Using "
            "the Discrete Element Method"
        ),
        "source_figure": "Figure 4 calculation series",
        "source_publisher_pdf_sha256": SOURCE_PUBLISHER_PDF_SHA256,
        "pixel_source_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "series_selection": {
            "calculation": "gray dashed line with open square markers",
            "experiment_excluded": "solid black line with filled diamond markers",
            "audit": (
                "All nine marker centers were traced from the published calculation "
                "squares, independently of the experimental diamonds."
            ),
        },
        "role_boundary": (
            "This curve checks consistency with the source paper's DEM result. It is "
            "not experimental evidence and cannot satisfy the external-validation gate."
        ),
        "rendering": (
            "Publisher PDF page 4 rendered at 300 dpi; chart cropped at "
            "x=300:1250, y=180:1050 px."
        ),
        "axis_calibration": {
            "top_pixel": AXIS_TOP_PX,
            "top_value": AXIS_TOP_VALUE,
            "bottom_pixel": AXIS_BOTTOM_PX,
            "bottom_value": AXIS_BOTTOM_VALUE,
        },
        "uncertainty_boundary": (
            "Tolerance records marker-center digitization resolution only; it is not "
            "source-model uncertainty."
        ),
        "rows": len(output),
    }


def main() -> int:
    """Write the converted calculation profile and traceable metadata."""
    args = parse_args()
    source = Path(args.pixels).resolve()
    output_path = Path(args.out).resolve()
    metadata_path = Path(args.metadata).resolve()
    output = convert_pixels(pd.read_csv(source))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    metadata_path.write_text(
        json.dumps(build_metadata(source, output), indent=2), encoding="utf-8"
    )
    print(output.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
