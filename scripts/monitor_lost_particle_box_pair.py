#!/usr/bin/env python3
"""Monitor paired original/buffered boxes and classify the loss hypothesis."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


THERMO_RE = re.compile(r"(?m)^\s*(\d+)\s+(\d+)\s+[-+0-9.eE]+")
LOST_RE = re.compile(r"Lost atoms|ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b", re.I)


def parse_args() -> argparse.Namespace:
    """Parse paired run directories, output path, and polling interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True)
    parser.add_argument("--buffer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    return parser.parse_args()


def read_run_state(directory: Path) -> dict[str, object]:
    """Read process, thermo, fatal-signature, and completion state for one run."""
    stdout = directory / "run_stdout.log"
    stderr = directory / "run_stderr.log"
    text = ""
    for path in (stdout, stderr):
        if path.is_file():
            text += path.read_text(encoding="utf-8", errors="ignore")
    rows = [(int(step), int(atoms)) for step, atoms in THERMO_RE.findall(text)]
    pid_path = directory / "diagnostic.pid"
    pid = int(pid_path.read_text().strip()) if pid_path.is_file() else None
    alive = pid is not None and Path(f"/proc/{pid}").exists()
    return {
        "directory": str(directory.resolve()),
        "pid": pid,
        "alive": alive,
        "latest_step": None if not rows else rows[-1][0],
        "latest_atoms": None if not rows else rows[-1][1],
        "initial_atoms": None if not rows else rows[0][1],
        "fatal_signature": bool(LOST_RE.search(text)),
        "completed": "Loop time of" in text and not LOST_RE.search(text),
    }


def classify(control: dict[str, object], buffer: dict[str, object]) -> str:
    """Return a conservative paired-diagnostic verdict."""
    if control["fatal_signature"]:
        failure_step = control["latest_step"]
        buffer_reached = (
            failure_step is not None
            and buffer["latest_step"] is not None
            and int(buffer["latest_step"]) >= int(failure_step)
        )
        buffer_conserved = (
            buffer["initial_atoms"] is not None
            and buffer["latest_atoms"] == buffer["initial_atoms"]
            and not buffer["fatal_signature"]
        )
        if buffer_reached and buffer_conserved:
            return "supports_computational_box_margin"
        if buffer["fatal_signature"]:
            return "box_margin_hypothesis_rejected_or_insufficient"
        return "control_failed_buffer_not_yet_at_matched_step"
    if buffer["fatal_signature"]:
        return "buffer_failed_before_control"
    if control["completed"] and buffer["completed"]:
        return "no_loss_observed_in_paired_window"
    return "running"


def main() -> int:
    """Poll until the paired diagnostic reaches a terminal interpretable state."""
    args = parse_args()
    if args.poll_seconds <= 0.0:
        raise ValueError("poll-seconds must be positive")
    control_dir = Path(args.control).resolve()
    buffer_dir = Path(args.buffer).resolve()
    out = Path(args.out).resolve()
    terminal = {
        "supports_computational_box_margin",
        "box_margin_hypothesis_rejected_or_insufficient",
        "buffer_failed_before_control",
        "no_loss_observed_in_paired_window",
    }
    while True:
        control = read_run_state(control_dir)
        buffer = read_run_state(buffer_dir)
        verdict = classify(control, buffer)
        result = {
            "verdict": verdict,
            "control": control,
            "buffer": buffer,
            "interpretation": (
                "Only a control failure followed by buffered conservation at an equal or later relative step supports the margin hypothesis."
            ),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        temporary = out.with_suffix(out.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temporary.replace(out)
        print(json.dumps(result), flush=True)
        if verdict in terminal:
            return 0 if verdict == "supports_computational_box_margin" else 2
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
