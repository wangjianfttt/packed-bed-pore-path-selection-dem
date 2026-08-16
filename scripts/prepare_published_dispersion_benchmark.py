#!/usr/bin/env python3
"""Convert traceable Kikuchi-2015 figure pixels into benchmark values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SOURCE_DOI = "10.2355/isijinternational.55.1313"
SOURCE_PUBLISHER_PDF_SHA256 = "f50547be73b3dc87efa0c9c2bd762827e2ff8a306259dcc6a7db483cf55319d7"
AXIS_TOP_PX = 97.0
AXIS_BOTTOM_PX = 536.0
AXIS_TOP_VALUE = 5.0
AXIS_BOTTOM_VALUE = 0.0


def parse_args() -> argparse.Namespace:
    """Parse command-line paths for digitization input and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", required=True, help="CSV of manually audited marker-centre pixels.")
    parser.add_argument("--out", required=True, help="Converted experimental-profile CSV.")
    parser.add_argument("--metadata", required=True, help="Digitization metadata JSON.")
    return parser.parse_args()


def pixel_to_collection_ratio(y_pixel: pd.Series) -> pd.Series:
    """Map vertical image pixels to the plotted collection ratio."""
    scale = (AXIS_TOP_VALUE - AXIS_BOTTOM_VALUE) / (AXIS_BOTTOM_PX - AXIS_TOP_PX)
    return AXIS_BOTTOM_VALUE + (AXIS_BOTTOM_PX - y_pixel.astype(float)) * scale


def convert_pixels(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert marker centres and pixel tolerances to plot-coordinate values."""
    required = {"radius_mm", "experiment_center_y_px", "digitization_tolerance_px"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing digitization columns: {sorted(missing)}")
    output = frame.copy()
    output["experimental_collection_ratio"] = pixel_to_collection_ratio(output["experiment_center_y_px"])
    scale = (AXIS_TOP_VALUE - AXIS_BOTTOM_VALUE) / (AXIS_BOTTOM_PX - AXIS_TOP_PX)
    output["digitization_tolerance_collection_ratio"] = output["digitization_tolerance_px"].astype(float) * scale
    if not output["experimental_collection_ratio"].between(0.0, 5.0).all():
        raise ValueError("Digitized values fall outside the published plot axes.")
    return output


def build_metadata(source: Path, output: pd.DataFrame) -> dict[str, object]:
    """Build traceable metadata for the manually audited experimental series."""
    return {
        "source_doi": SOURCE_DOI,
        "source_authors": "Kikuchi, Kon, Ueda, Natsui, Inoue, and Ariyama",
        "source_title": "Analysis of Powder Motion in a Packed Bed of Blast Furnace Using the Discrete Element Method",
        "source_figure": "Figure 4 experimental series",
        "source_publisher_pdf_sha256": SOURCE_PUBLISHER_PDF_SHA256,
        "pixel_source_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "series_selection": {
            "experiment": "solid black line with filled diamond markers",
            "calculation_excluded": "gray dashed line with open square markers",
            "audit": "All nine digitized marker centres belong to the experimental diamond series.",
        },
        "rendering": "Publisher PDF page 4 rendered at 300 dpi; chart cropped at x=300:1250, y=180:1050 px.",
        "axis_calibration": {
            "top_pixel": AXIS_TOP_PX,
            "top_value": AXIS_TOP_VALUE,
            "bottom_pixel": AXIS_BOTTOM_PX,
            "bottom_value": AXIS_BOTTOM_VALUE,
        },
        "uncertainty_boundary": "Tolerance records marker-centre digitization resolution only; it is not experimental uncertainty.",
        "rows": len(output),
    }


def main() -> int:
    """Write the converted profile and its source/calibration metadata."""
    args = parse_args()
    source = Path(args.pixels).resolve()
    output_path = Path(args.out).resolve()
    metadata_path = Path(args.metadata).resolve()
    output = convert_pixels(pd.read_csv(source))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    metadata = build_metadata(source, output)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(output.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
