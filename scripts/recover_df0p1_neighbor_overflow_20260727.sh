#!/usr/bin/env bash
# Resume the approved df/dp=0.1 high-loading CT case after neighbor storage overflow.
set -euo pipefail

CASE_DIR=/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision/geometric_clogging_branch/paper1_clogging_df0p1_ug0p5_n30000
RUN_ID=paper1_clogging_df0p1_ug0p5_n30000
BIN=/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04
INPUT_SHA256=3bd5183ef3c3c0353ed1fc0c1ace8d178ebcd12c941759d8b7cc432c5854c693
CHECKPOINT_STEP=17500000
TARGET_STEP=25125000

exec 9>"$CASE_DIR/.transport_case.lock"
flock -n 9 || {
  echo "case_lock_busy=$RUN_ID" >&2
  exit 75
}

for pid in $(pgrep -x lmp_mpi_ubuntu-22.04 || true); do
  if [[ "$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)" == "$CASE_DIR" ]]; then
    echo "case_already_running pid=$pid" >&2
    exit 76
  fi
done

cd "$CASE_DIR"
actual_sha=$(sha256sum in.checkpoint_continuation | awk '{print $1}')
[[ "$actual_sha" == "$INPUT_SHA256" ]] || {
  echo "continuation_input_sha_mismatch expected=$INPUT_SHA256 actual=$actual_sha" >&2
  exit 77
}
grep -Fq 'if "${checkpoint_step} != 17500000" then "quit 1"' in.checkpoint_continuation
grep -Fq 'neigh_modify one 20000 page 200000' in.checkpoint_continuation
grep -Fq 'run 7625000' in.checkpoint_continuation
if grep -Eq 'insert/rate/region|particletemplate/sphere|particledistribution/discrete' \
  in.checkpoint_continuation; then
  echo "continuation_input_retains_particle_creation" >&2
  exit 78
fi

marker="CHECKPOINT_CONTINUATION_START step=$CHECKPOINT_STEP"
printf '\n%s\nNEIGHBOR_STORAGE_RECOVERY one=20000 page=200000 input_sha256=%s\n' \
  "$marker" "$INPUT_SHA256" >> run_stdout.log
printf '\n%s\nNEIGHBOR_STORAGE_RECOVERY one=20000 page=200000 input_sha256=%s\n' \
  "$marker" "$INPUT_SHA256" >> run_stderr.log
printf '%s recovery_start case=%s checkpoint=%s target=%s np=3 input_sha256=%s\n' \
  "$(date -Is)" "$RUN_ID" "$CHECKPOINT_STEP" "$TARGET_STEP" "$INPUT_SHA256" \
  > neighbor_overflow_recovery_20260727.log

mpirun -np 3 "$BIN" -in in.checkpoint_continuation \
  >> run_stdout.log 2>> run_stderr.log

for path in \
  "${RUN_ID}_all_${TARGET_STEP}.dump" \
  "${RUN_ID}_type2_${TARGET_STEP}.dump" \
  "${RUN_ID}.restart"; do
  [[ -s "$path" ]] || {
    echo "terminal_artifact_missing=$path" >&2
    exit 79
  }
done
printf '%s recovery_complete case=%s target=%s\n' \
  "$(date -Is)" "$RUN_ID" "$TARGET_STEP" \
  >> neighbor_overflow_recovery_20260727.log
