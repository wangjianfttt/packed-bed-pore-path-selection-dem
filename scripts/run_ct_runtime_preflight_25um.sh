#!/usr/bin/env bash
# Run the clean-bed 25 um CT scalability preflight at low scheduling priority.
set -euo pipefail

ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
BED=${BED_DATA:-$ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data}
OUT=${CT_PREFLIGHT_OUT:-$ROOT/analysis_results/ct_runtime_preflight_25um.json}

exec nice -n 10 python3 "$ROOT/analysis_scripts/preflight_ct_runtime.py" \
  --bed-data "$BED" \
  --voxel-size 2.5e-5 \
  --out "$OUT"
