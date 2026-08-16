#!/usr/bin/env python3
"""Bind locally rendered R figures to synchronized terminal P4/K5 tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from validate_ct_resolution_figure_binding import validate_binding


GEOMETRIC_STEMS = (
    "geometric_clogging_ct_summary",
    "breakthrough_vs_hydraulic_degradation",
    "ct_resolution_convergence",
)
PATHWAY_STEMS = ("screening_clogging_pathway",)
BOUND_FORMATS = ("pdf", "eps", "tiff", "png", "svg")
COMPLETION_FORMATS = ("pdf", "eps", "tiff")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometric-dir", required=True)
    parser.add_argument("--pathway-dir", required=True)
    parser.add_argument("--r-script", required=True)
    parser.add_argument("--completion", required=True)
    parser.add_argument("--out-binding", required=True)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(path)


def main() -> None:
    args = parse_args()
    geometric = Path(args.geometric_dir).resolve()
    pathway = Path(args.pathway_dir).resolve()
    r_script = Path(args.r_script).resolve()
    completion_path = Path(args.completion).resolve()
    binding_path = Path(args.out_binding).resolve()
    inputs = {
        "geometric_results": geometric / "geometric_clogging_results.csv",
        "geometric_profiles": geometric / "geometric_clogging_axial_profiles.csv",
        "screening_pathway": pathway / "screening_clogging_pathway.csv",
        "ct_resolution": geometric / "ct_resolution_convergence.csv",
        "topology_df0p1": geometric / "high_loading_topology_resolution"
        / "df0p1_n30000" / "ct_topology_resolution.csv",
        "topology_df0p2": geometric / "high_loading_topology_resolution"
        / "df0p2_n30000" / "ct_topology_resolution.csv",
    }
    outputs = {
        **{
            f"geometric_clogging/{stem}.{suffix}": geometric / f"{stem}.{suffix}"
            for stem in GEOMETRIC_STEMS
            for suffix in BOUND_FORMATS
        },
        **{
            f"screening_clogging_pathway/{stem}.{suffix}": pathway / f"{stem}.{suffix}"
            for stem in PATHWAY_STEMS
            for suffix in BOUND_FORMATS
        },
        "geometric_clogging/terminal_p4_k5_r_figure_qa.txt": geometric
        / "terminal_p4_k5_r_figure_qa.txt",
        "geometric_clogging/terminal_p4_r_validation.json": geometric
        / "terminal_p4_r_validation.json",
    }
    for path in (*inputs.values(), *outputs.values(), r_script, completion_path):
        require_file(path)
    p4_validation_path = outputs[
        "geometric_clogging/terminal_p4_r_validation.json"
    ]
    p4_validation = json.loads(p4_validation_path.read_text(encoding="utf-8"))
    qa_path = outputs["geometric_clogging/terminal_p4_k5_r_figure_qa.txt"]
    qa = dict(
        line.split("=", 1)
        for line in qa_path.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    if not (
        p4_validation.get("status") == "complete_terminal_p4_r_validation"
        and p4_validation.get("backend") == "R_only"
        and p4_validation.get("terminal_mode") is True
        and p4_validation.get("all_checks_passed") is True
        and int(p4_validation.get("check_count", 0)) >= 10
        and qa.get("status") == "terminal_five_case"
        and qa.get("backend") == "R_only"
        and qa.get("p4_r_validation_passed") == "true"
        and int(qa.get("p4_r_validation_check_count", 0))
        == int(p4_validation.get("check_count", -1))
    ):
        raise ValueError("R-only terminal P4 numerical validation is incomplete")

    # Build the eight-panel metadata from the synchronized numerical inputs and
    # the locally rendered R outputs, then regenerate the independent source check.
    ct_metadata_path = geometric / "ct_resolution_convergence_figure.json"
    ct_binding_path = geometric / "ct_resolution_convergence_binding.json"
    topology_labels: set[str] = set()
    for path in (inputs["topology_df0p1"], inputs["topology_df0p2"]):
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        labels = {str(row.get("case_label", "")).strip() for row in rows}
        topology_labels.update(label for label in labels if label)
    ct_metadata = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "panel_count": 8,
        "topology_panels_included": True,
        "topology_case_labels": sorted(topology_labels),
        "input_sha256": {
            str(inputs[name]): sha256(inputs[name])
            for name in ("ct_resolution", "topology_df0p1", "topology_df0p2")
        },
        "output_sha256": {
            suffix: sha256(geometric / f"ct_resolution_convergence.{suffix}")
            for suffix in ("pdf", "eps", "tiff", "png")
        },
        "local_render_backend": "R_only",
        "local_render_script_sha256": sha256(r_script),
        "scope": (
            "Numerical-CT grid sensitivity; topology panels are finite-resolution "
            "morphological descriptors, not proof of a clogging phase transition."
        ),
    }
    temporary = ct_metadata_path.with_suffix(ct_metadata_path.suffix + ".tmp")
    temporary.write_text(json.dumps(ct_metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ct_metadata_path)
    ct_binding = validate_binding(
        inputs["ct_resolution"],
        [inputs["topology_df0p1"], inputs["topology_df0p2"]],
        ct_metadata_path,
    )
    temporary = ct_binding_path.with_suffix(ct_binding_path.suffix + ".tmp")
    temporary.write_text(json.dumps(ct_binding, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ct_binding_path)

    original = completion_path.read_bytes()
    completion = json.loads(original)
    artifacts = completion.get("artifacts", {})
    if not (
        completion.get("status") in {"complete", "complete_numerical_evidence"}
        and isinstance(artifacts, dict)
        and int(completion.get("artifact_count", -1)) == len(artifacts)
    ):
        raise ValueError("geometric numerical completion record is not complete")
    for stem in GEOMETRIC_STEMS:
        for suffix in COMPLETION_FORMATS:
            ending = f"/geometric_clogging/{stem}.{suffix}"
            keys = [str(key) for key in artifacts if str(key).endswith(ending)]
            key = keys[0] if len(keys) == 1 else str(geometric / f"{stem}.{suffix}")
            if len(keys) > 1:
                raise ValueError(f"completion record binds more than one {ending}")
            artifacts[key] = sha256(geometric / f"{stem}.{suffix}")
    for local_path in (
        ct_metadata_path,
        ct_binding_path,
        p4_validation_path,
        qa_path,
    ):
        ending = f"/geometric_clogging/{local_path.name}"
        keys = [str(key) for key in artifacts if str(key).endswith(ending)]
        key = keys[0] if len(keys) == 1 else str(local_path)
        if len(keys) > 1:
            raise ValueError(f"completion record binds more than one {ending}")
        artifacts[key] = sha256(local_path)
    completion["status"] = "complete"
    completion["artifact_count"] = len(artifacts)
    completion["local_figure_render"] = {
        "backend": "R_only",
        "rendered_at_utc": datetime.now(timezone.utc).isoformat(),
        "r_script": str(r_script),
        "r_script_sha256": sha256(r_script),
        "remote_completion_before_local_render_sha256": hashlib.sha256(original).hexdigest(),
        "binding": str(binding_path),
        "p4_r_validation": str(p4_validation_path),
        "p4_r_validation_sha256": sha256(p4_validation_path),
        "p4_r_validation_check_count": int(p4_validation["check_count"]),
    }
    temporary = completion_path.with_suffix(completion_path.suffix + ".tmp")
    temporary.write_text(json.dumps(completion, indent=2) + "\n", encoding="utf-8")
    temporary.replace(completion_path)

    payload = {
        "schema_version": 1,
        "status": "complete_terminal_p4_k5_r_figure_binding",
        "backend": "R_only",
        "scope": (
            "R-only render plus independent numerical checks of the completed "
            "P4 table, inventory partition, CT resolution and topology triplets"
        ),
        "r_script": {"path": str(r_script), "sha256": sha256(r_script)},
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in inputs.items()
        },
        "outputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in outputs.items()
        },
        "p4_r_validation": {
            "path": str(p4_validation_path),
            "sha256": sha256(p4_validation_path),
            "status": p4_validation["status"],
            "check_count": int(p4_validation["check_count"]),
            "all_checks_passed": p4_validation["all_checks_passed"],
        },
        "geometric_completion": {
            "path": str(completion_path),
            "sha256": sha256(completion_path),
            "r_figure_hashes_rebound": True,
        },
    }
    binding_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = binding_path.with_suffix(binding_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(binding_path)
    print(f"R_TERMINAL_FIGURE_BINDING_COMPLETE outputs={len(outputs)}")


if __name__ == "__main__":
    main()
