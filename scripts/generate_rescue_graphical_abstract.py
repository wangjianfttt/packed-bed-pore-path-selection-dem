#!/usr/bin/env python3
"""Run the R-only Paper 1 graphical-abstract renderer and bind its outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _r_versions(rscript: str) -> dict[str, str]:
    expression = (
        "cat(R.version.string, as.character(packageVersion('svglite')), "
        "as.character(packageVersion('ragg')), sep='|')"
    )
    result = subprocess.run(
        [rscript, "--vanilla", "-e", expression],
        check=True,
        capture_output=True,
        text=True,
    )
    r_version, svglite_version, ragg_version = result.stdout.strip().split("|")
    return {
        "R": r_version,
        "svglite": svglite_version,
        "ragg": ragg_version,
    }


def _load_pathway_metrics(path: Path) -> dict[str, int]:
    """Read the formal event count and top-lid count used by the figure label."""
    record = json.loads(path.read_text(encoding="utf-8"))
    event_count = record.get("resolved_events")
    top_lid_count = record.get("top_wall_summary", {}).get(
        "nearest_top_wall_event_count"
    )
    if record.get("status") != "complete_directional_clean_outlet_wall_enrichment":
        raise ValueError("Directional wall evidence is not complete")
    if event_count != 42 or top_lid_count != 30:
        raise ValueError(
            "Graphical-abstract pathway counts do not match the formal 42-event result"
        )
    return {"event_count": event_count, "top_lid_count": top_lid_count}


def build_graphical_abstract(out_base: Path) -> list[Path]:
    """Render editable/vector and high-resolution raster formats in R."""
    out_base = Path(out_base).resolve()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required for the formal graphical abstract")
    wrapper = Path(__file__).resolve()
    renderer = wrapper.with_name("render_rescue_graphical_abstract.R")
    if not renderer.is_file():
        raise FileNotFoundError(renderer)
    paper_root = wrapper.parent.parent
    pathway_source = (
        paper_root
        / "results"
        / "production"
        / "open_outlet_evidence"
        / "tables"
        / "open_outlet_directional_wall_enrichment.json"
    )
    if not pathway_source.is_file():
        raise FileNotFoundError(pathway_source)
    pathway_metrics = _load_pathway_metrics(pathway_source)
    pathway_label = (
        f"{pathway_metrics['event_count']} events: "
        f"{pathway_metrics['top_lid_count']} near lid; release-position memory"
    )
    design_sources = (
        paper_root / "graphical_abstract_rescue_brief.md",
        paper_root / "graphical_abstract_rescue_caption.md",
    )
    missing_design_sources = [
        str(path) for path in design_sources if not path.is_file()
    ]
    if missing_design_sources:
        raise FileNotFoundError(
            "graphical-abstract design source missing: "
            + ", ".join(missing_design_sources)
        )
    subprocess.run(
        [rscript, "--vanilla", str(renderer), str(out_base), pathway_label],
        check=True,
    )
    outputs = [out_base.with_suffix(suffix) for suffix in (".svg", ".pdf", ".tiff", ".png")]
    missing = [str(path) for path in outputs if not path.is_file() or path.stat().st_size <= 1000]
    if missing:
        raise RuntimeError(f"R graphical-abstract outputs are missing or too small: {missing}")
    provenance = {
        "schema_version": 4,
        "artifact_class": "graphical_abstract",
        "rendering_method": "deterministic_R_vector_and_raster_export",
        "rendering_backend": "R_only",
        "rendering_engine": _r_versions(rscript),
        "source_script": {
            "name": wrapper.name,
            "sha256": _sha256(wrapper),
        },
        "rendering_script": {
            "name": renderer.name,
            "sha256": _sha256(renderer),
        },
        "design_sources": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in design_sources
        },
        "scientific_sources": {
            pathway_source.name: {
                "sha256": _sha256(pathway_source),
                "bytes": pathway_source.stat().st_size,
                "extracted_values": pathway_metrics,
            }
        },
        "image_generation_policy": {
            "general_purpose_generative_image_model_invoked": False,
            "underlying_data_or_geometry_fabricated": False,
            "classification": "author_controlled_R_scientific_illustration_workflow",
            "statement": (
                "The R renderer uses fixed coordinates, geometric primitives and explicit "
                "labels; it does not invoke a generative image model."
            ),
        },
        "outputs": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in outputs
        },
    }
    out_base.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-base", required=True)
    args = parser.parse_args()
    for path in build_graphical_abstract(Path(args.out_base)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
