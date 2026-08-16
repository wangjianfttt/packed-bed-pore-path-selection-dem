#!/usr/bin/env python3
"""Release final TeX and Word highlights only after both scientific gates pass."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree


HOLD = "INTERNAL EVIDENCE GATE - NOT FOR SUBMISSION"
P4_PLACEHOLDER = "{{P4_MECHANISM_HIGHLIGHT}}"
P4_ADMISSION_HIGHLIGHT = (
    "Five cases separate outlet release and structure; two show upstream admission."
)
P4_NEUTRAL_HIGHLIGHT = (
    "Five cases separate outlet release and structure; two show post-feed rearrangement."
)
P4_CASES = {
    "paper1_clogging_df0p1_ug0p5_n30000",
    "paper1_clogging_df0p2_ug0p5_n30000",
}
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def validate_release(gate_path: Path, closure_path: Path) -> None:
    """Require a passing submission gate and complete reviewer closure."""

    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    if gate.get("submission_gate_passed") is not True:
        raise ValueError("Submission gate has not passed")
    if closure.get("all_reviewer_issues_closed") is not True:
        raise ValueError("Reviewer closure is incomplete")


def _case_records(payload: dict[str, object]) -> list[dict[str, object]]:
    """Normalize the R jsonlite representation of the two terminal case rows."""

    raw = payload.get("case_metrics")
    values = list(raw.values()) if isinstance(raw, dict) else raw
    if not isinstance(values, list):
        raise ValueError("Terminal P4 particle balances lack case metrics")
    records: list[dict[str, object]] = []
    for value in values:
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if not isinstance(value, dict):
            raise ValueError("Terminal P4 case metric has an invalid structure")
        records.append(value)
    return records


def p4_mechanism_highlight(path: Path) -> str:
    """Choose the P4 highlight only from complete terminal particle balances."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not (
        payload.get("status") == "complete_terminal_postfeed_particle_kinematics"
        and payload.get("manuscript_claims_allowed") is True
        and payload.get("analysis_mode") == "terminal"
        and int(payload.get("source_frame_count", -1)) == 84
        and int(payload.get("source_particle_rows", -1)) == 2_520_000
        and payload.get("all_frames_have_30000_unique_particles") is True
    ):
        raise ValueError("P4 particle balances are not the complete terminal result")
    records = _case_records(payload)
    if len(records) != 2 or {str(row.get("case_id")) for row in records} != P4_CASES:
        raise ValueError("Terminal P4 result must contain the two frozen cases")
    directions: list[bool] = []
    for row in records:
        ratio = float(row["observed_to_exact_slab_volume_ratio"])
        if not math.isfinite(ratio) or abs(ratio - 1.0) > 0.03:
            raise ValueError("Terminal P4 exact-volume closure exceeds 3%")
        duration = float(row["duration_ms"])
        change = int(row["net_packed_count_change"])
        particle_volume = float(row["fine_particle_volume_m3"])
        count_rate = float(row["net_packed_count_rate_per_ms"])
        solid_rate = float(row["net_admitted_solid_volume_rate_m3_per_ms"])
        void_change = float(row["void_loss_change"])
        void_rate = float(row["void_loss_change_rate_per_ms"])
        values = (
            duration,
            particle_volume,
            count_rate,
            solid_rate,
            void_change,
            void_rate,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Terminal P4 direction metrics are non-finite")
        if duration <= 0 or particle_volume <= 0:
            raise ValueError("Terminal P4 duration or particle volume is invalid")
        expected_count_rate = change / duration
        expected_solid_rate = change * particle_volume / duration
        expected_void_rate = void_change / duration
        if not (
            math.isclose(count_rate, expected_count_rate, rel_tol=1e-10, abs_tol=1e-15)
            and math.isclose(
                solid_rate, expected_solid_rate, rel_tol=1e-10, abs_tol=1e-30
            )
            and math.isclose(void_rate, expected_void_rate, rel_tol=1e-10, abs_tol=1e-15)
        ):
            raise ValueError("Terminal P4 rate metrics are internally inconsistent")
        directions.append(
            change > 0
            and count_rate > 0
            and solid_rate > 0
            and void_change > 0
            and void_rate > 0
        )
    if all(directions):
        return P4_ADMISSION_HIGHLIGHT
    return P4_NEUTRAL_HIGHLIGHT


def load_highlights(path: Path, p4_kinematics: Path) -> list[str]:
    """Resolve exactly five concise Elsevier highlights from terminal evidence."""

    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 5 or lines.count(P4_PLACEHOLDER) != 1:
        raise ValueError("Highlights template must contain one P4 mechanism placeholder")
    lines = [
        p4_mechanism_highlight(p4_kinematics) if line == P4_PLACEHOLDER else line
        for line in lines
    ]
    if any(len(line) > 85 for line in lines):
        raise ValueError("Final Highlights must contain five lines of at most 85 characters")
    if any(HOLD in line for line in lines):
        raise ValueError("Final Highlights template still contains the hold marker")
    return lines


def write_tex(path: Path, lines: list[str]) -> None:
    """Write one Elsevier-style itemized Highlights source."""

    body = "\n".join(r"\item " + line for line in lines)
    path.write_text("\\begin{itemize}\n" + body + "\n\\end{itemize}\n", encoding="utf-8")


def update_docx(path: Path, lines: list[str]) -> None:
    """Replace five highlight paragraphs directly in OOXML, preserving layout."""

    with zipfile.ZipFile(path, "r") as source:
        document_xml = source.read("word/document.xml")
        members = {name: source.read(name) for name in source.namelist() if name != "word/document.xml"}
    root = ElementTree.fromstring(document_xml)
    namespace = {"w": W_NS}
    paragraphs = []
    for paragraph in root.findall(".//w:p", namespace):
        text_nodes = paragraph.findall(".//w:t", namespace)
        visible = "".join(node.text or "" for node in text_nodes).strip()
        if visible:
            paragraphs.append((visible, text_nodes))
    if len(paragraphs) != 7 or paragraphs[0][0] != "Highlights" or not paragraphs[1][0].startswith("Journal: Powder Technology"):
        raise ValueError(f"Unexpected Highlights OOXML structure: {path}")
    for (_, nodes), replacement in zip(paragraphs[2:], lines):
        if not nodes:
            raise ValueError(f"Highlight paragraph has no text node: {path}")
        nodes[0].text = replacement
        for node in nodes[1:]:
            node.text = ""
    updated = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".docx", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as target:
            for name, content in members.items():
                target.writestr(name, content)
            target.writestr("word/document.xml", updated)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    """Validate both gates and release all requested Highlights artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-gate", required=True)
    parser.add_argument("--reviewer-closure", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--p4-kinematics", required=True)
    parser.add_argument("--tex", required=True)
    parser.add_argument("--docx", action="append", default=[])
    args = parser.parse_args()
    validate_release(Path(args.submission_gate), Path(args.reviewer_closure))
    lines = load_highlights(Path(args.template), Path(args.p4_kinematics))
    write_tex(Path(args.tex), lines)
    for value in args.docx:
        update_docx(Path(value), lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
