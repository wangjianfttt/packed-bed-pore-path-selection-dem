#!/usr/bin/env python3
"""Select a predeclared frozen or dynamic published-benchmark route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def select_route(
    frozen_decision: dict[str, object] | None,
    dynamic_monitor: dict[str, object] | None,
    minimum_common_age_s: float = 0.4,
    material_delta: float = 0.05,
) -> dict[str, object]:
    """Return a route decision without promoting monitoring data as validation.

    The dynamic scout can require a formal dynamic source-count calculation,
    but it can never replace that calculation. A positive dynamic-minus-frozen
    collection difference is required because only relief of frozen-skeleton
    arrest motivates the contingency route.
    """
    if minimum_common_age_s <= 0.0 or material_delta <= 0.0:
        raise ValueError("Route-selection age and material delta must be positive")
    scope = (
        "route selection only; the dynamic scout cannot validate the radial "
        "profile or replace formal dynamic 12,000- and 60,000-particle cases"
    )
    if not frozen_decision:
        return {
            "status": "pending",
            "route": "waiting_for_frozen_terminal_decision",
            "scope": scope,
        }
    frozen_status = str(frozen_decision.get("status", "missing"))
    if frozen_status == "terminal_complete":
        return {
            "status": "selected",
            "route": "formal_frozen_source_count_subject_to_6000_bed_mode_gate",
            "frozen_terminal_status": frozen_status,
            "scope": scope,
        }
    terminal_failure = frozen_status in {
        "terminal_failed",
        "maximum_post_feed_time_reached",
        "terminal_cap_reached",
    }
    if not terminal_failure:
        return {
            "status": "pending",
            "route": "waiting_for_frozen_terminal_decision",
            "frozen_terminal_status": frozen_status,
            "scope": scope,
        }
    if not dynamic_monitor:
        return {
            "status": "pending",
            "route": "waiting_for_dynamic_matched_age_monitor",
            "frozen_terminal_status": frozen_status,
            "scope": scope,
        }
    common_age = dynamic_monitor.get("common_post_feed_age_s")
    delta = dynamic_monitor.get("dynamic_minus_frozen_collection_fraction")
    comparison_ready = bool(
        dynamic_monitor.get("comparison_status") == "matched_age_available"
        and common_age is not None
        and float(common_age) >= minimum_common_age_s
        and delta is not None
    )
    if not comparison_ready:
        return {
            "status": "pending",
            "route": "waiting_for_dynamic_matched_age_monitor",
            "frozen_terminal_status": frozen_status,
            "scope": scope,
        }
    dynamic_relief = float(delta) > material_delta
    return {
        "status": "selected",
        "route": (
            "formal_dynamic_source_count_required"
            if dynamic_relief
            else "external_profile_validation_unavailable"
        ),
        "frozen_terminal_status": frozen_status,
        "common_post_feed_age_s": float(common_age),
        "dynamic_minus_frozen_collection_fraction": float(delta),
        "minimum_common_age_s": minimum_common_age_s,
        "material_positive_delta_required": material_delta,
        "required_formal_dynamic_particle_counts": (
            [12000, 60000] if dynamic_relief else []
        ),
        "scope": scope,
    }


def read_optional_json(path: str | None) -> dict[str, object] | None:
    """Read an optional JSON object, returning None for an absent path."""
    if not path:
        return None
    candidate = Path(path)
    if not candidate.exists():
        return None
    data = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {candidate}")
    return data


def parse_args() -> argparse.Namespace:
    """Parse terminal-decision, matched-age monitor and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-decision")
    parser.add_argument("--dynamic-monitor")
    parser.add_argument("--minimum-common-age", type=float, default=0.4)
    parser.add_argument("--material-delta", type=float, default=0.05)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the route decision atomically."""
    args = parse_args()
    result = select_route(
        read_optional_json(args.frozen_decision),
        read_optional_json(args.dynamic_monitor),
        minimum_common_age_s=args.minimum_common_age,
        material_delta=args.material_delta,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
