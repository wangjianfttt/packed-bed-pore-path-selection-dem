#!/usr/bin/env bash
# Run the Paper 1 cross-platform checks only from a complete project layout.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
RESCUE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PAPER1_ROOT=$(cd "$RESCUE_ROOT/.." && pwd)
PROJECT_ROOT=$(cd "$RESCUE_ROOT/../../.." && pwd)
SUBMISSION_SOURCE=$PAPER1_ROOT/submission_ready/Powder_Technology_upload_ready/source
MODE=${1:---preflight-only}
LOG_DIR=${PAPER1_WINDOWS_LOG_DIR:-$RESCUE_ROOT/results/windows_portability_regression}

case "$MODE" in
  --preflight-only|--focused|--full) ;;
  *)
    echo "usage: $0 [--preflight-only|--focused|--full]" >&2
    exit 2
    ;;
esac

require_file() {
  local path=$1
  local description=$2
  if [[ ! -s "$path" ]]; then
    echo "Paper 1 Windows preflight failed: missing $description" >&2
    echo "expected path: $path" >&2
    exit 3
  fi
}

require_dir() {
  local path=$1
  local description=$2
  if [[ ! -d "$path" ]]; then
    echo "Paper 1 Windows preflight failed: missing $description" >&2
    echo "expected path: $path" >&2
    exit 3
  fi
}

require_dir "$SUBMISSION_SOURCE" "sibling submission_ready source directory"
require_file "$SUBMISSION_SOURCE/main_rescue_working.tex" "working manuscript"
require_file "$PROJECT_ROOT/configs/base.yaml" "project/configs/base.yaml"
require_file "$SCRIPT_DIR/check_paper1_submission_gate.py" "submission checker"
require_file "$RESCUE_ROOT/tests/test_cross_platform_path_resolution.py" \
  "cross-platform path test"
require_file "$RESCUE_ROOT/results/validation/kikuchi_duplicate_portable/archive_manifest.json" \
  "portable Kikuchi manifest"

python3 -c \
  "import numpy,pandas,PIL,matplotlib,yaml,scipy,pytest,pypdf; print('dependencies OK')"

echo "Paper 1 Windows preflight passed."
echo "rescue_root=$RESCUE_ROOT"
echo "submission_source=$SUBMISSION_SOURCE"
echo "project_root=$PROJECT_ROOT"

if [[ "$MODE" == "--preflight-only" ]]; then
  exit 0
fi

mkdir -p "$LOG_DIR"
FOCUSED_LOG=$LOG_DIR/focused_tests.log
FULL_LOG=$LOG_DIR/full_tests.log

cd "$RESCUE_ROOT"
MPLBACKEND=Agg PYTHONPYCACHEPREFIX=/tmp/paper1_pycache \
python3 -m pytest -q \
  tests/test_cross_platform_path_resolution.py \
  tests/test_prepare_rescue_reproducibility_package.py \
  tests/test_compare_kikuchi_duplicate_completion.py \
  tests/test_terminal_zero_pair_submission_checks.py \
  tests/test_early_seed_submission_checks.py \
  tests/test_terminal_deep_geometry_submission_checks.py \
  tests/test_validate_voxel_geometry.py \
  tests/test_aggregate_equal_volume_independent_ct.py \
  | tee "$FOCUSED_LOG"

grep -Eq "38 passed" "$FOCUSED_LOG" || {
  echo "Focused result was not the expected 38 passed; full tests were not run." >&2
  exit 4
}

if [[ "$MODE" == "--focused" ]]; then
  exit 0
fi

MPLBACKEND=Agg PYTHONPYCACHEPREFIX=/tmp/paper1_pycache \
python3 -m pytest -q | tee "$FULL_LOG"

grep -Eq "1591 passed" "$FULL_LOG" || {
  echo "Full result was not the expected 1591 passed." >&2
  exit 5
}

echo "Paper 1 Windows portability regression passed."
