#!/usr/bin/env bash
# Exercise the locked 0.04 s pairwise analysis before all parent runs terminate.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
CONFIG=${CONFIG:-$RESCUE_ROOT/configs/pairwise_model_form_interactions.json}
OUT=${OUT:-$RESCUE_ROOT/analysis_results/partial_pairwise_horizon_preflight_20260730}
COVERAGE_STEP=${COVERAGE_STEP:-81000000}
COVERAGE_TIME_S=${COVERAGE_TIME_S:-0.0405}

mkdir -p "$OUT/manifests" "$OUT/analysis"
exec 8>"$OUT/.pairwise_horizon_preflight.lock"
flock -n 8 || { echo pairwise_horizon_preflight_lock_busy >&2; exit 75; }

if [[ -e "$OUT/PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json" ]]; then
  echo "partial preflight directory contains a forbidden completion file" >&2
  exit 2
fi

for family in \
  combined_finite_re_dynamic_bed \
  combined_finite_re_full_vector \
  combined_full_vector_dynamic_bed; do
  source_manifest="$RESCUE_ROOT/combined_model_form_contingencies/$family/combined_model_form_manifest.csv"
  selected_manifest="$OUT/manifests/$family.csv"
  python3 - "$CONFIG" "$family" "$source_manifest" "$selected_manifest" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
family = sys.argv[2]
model = {
    "combined_finite_re_dynamic_bed": "finite_re_dynamic_bed",
    "combined_finite_re_full_vector": "finite_re_full_vector",
    "combined_full_vector_dynamic_bed": "full_vector_dynamic_bed",
}[family]
expected = [condition["run_ids"][model] for condition in config["conditions"]]
frame = pd.read_csv(sys.argv[3])
selected = frame.loc[frame["run_id"].isin(expected)].copy()
if len(selected) != 3 or set(selected["run_id"]) != set(expected):
    raise SystemExit(f"{family} does not contain the locked three cases")
selected["predeclared_role"] = selected["run_id"].map(
    {
        condition["run_ids"][model]: condition["role"]
        for condition in config["conditions"]
    }
)
selected.to_csv(sys.argv[4], index=False)
PY

  python3 "$ANALYSIS/analyze_open_outlet_transport.py" \
    --project-root "$PROJECT_ROOT" --manifest "$selected_manifest" \
    --out-dir "$OUT/analysis/$family" --outlet 0.045 --dt 5e-10 --n-bins 45 \
    --analysis-end-step "$COVERAGE_STEP" \
    --analysis-end-time "$COVERAGE_TIME_S" \
    --allow-horizon-without-final-restart
done

python3 "$ANALYSIS/analyze_pairwise_model_form_interactions.py" \
  --config "$CONFIG" \
  --analysis-root "baseline=$RESCUE_ROOT/analysis_results/early_sensitivity_decisions/matched_stokes_reference_analysis" \
  --analysis-root "finite_re=$RESCUE_ROOT/finite_re_drag_sensitivity/analysis_results" \
  --analysis-root "full_vector=$RESCUE_ROOT/vector_stokes_drag_sensitivity/analysis_results" \
  --analysis-root "dynamic_bed=$RESCUE_ROOT/dynamic_bed_sensitivity/analysis_results" \
  --analysis-root "finite_re_full_vector=$OUT/analysis/combined_finite_re_full_vector" \
  --analysis-root "finite_re_dynamic_bed=$OUT/analysis/combined_finite_re_dynamic_bed" \
  --analysis-root "full_vector_dynamic_bed=$OUT/analysis/combined_full_vector_dynamic_bed" \
  --out "$OUT"

python3 - "$OUT" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
summary_path = root / "pairwise_model_form_interactions_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
summary["status"] = "partial_horizon_preflight_parent_trajectories_incomplete"
summary["manuscript_claims_allowed"] = False
summary["terminal_stability_pending"] = True
summary_path.write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
)
fragment = root / "pairwise_model_form_interactions_fragment.tex"
preflight_fragment = (
    root / "pairwise_model_form_interactions_fragment.PRELIMINARY_NOT_FOR_MANUSCRIPT.tex"
)
fragment.replace(preflight_fragment)
artifacts = [
    root / "pairwise_model_form_metrics.csv",
    root / "pairwise_model_form_interactions.csv",
    root / "pairwise_model_form_condition_robustness.csv",
    summary_path,
    preflight_fragment,
]
payload = {
    "schema_version": 1,
    "status": "partial_horizon_preflight",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "analysis_horizon_s": 0.04,
    "parent_terminal_stability_required": True,
    "manuscript_claims_allowed": False,
    "formal_completion_marker_written": False,
    "artifacts": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in artifacts
    },
}
(root / "PARTIAL_PAIRWISE_HORIZON_PREFLIGHT.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY

test ! -e "$OUT/PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json"
test ! -e "$OUT/pairwise_model_form_interactions_fragment.tex"
printf '%s pairwise_horizon_preflight_complete_not_for_manuscript\n' \
  "$(date -Iseconds)" >> "$OUT/preflight.log"
