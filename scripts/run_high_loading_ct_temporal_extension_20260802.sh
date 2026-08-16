#!/usr/bin/env bash
# Process the 20 complete P4 frames added after the fixed 125-frame CT scan.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
OUT_ROOT=${OUT_ROOT:-/data2/paper1_ct_temporal_extension_20260802}
CPUS=${CPUS:-18,19,20,22,23,24,25,26,30,32,33,34,35,36,37,38,39,40,41,42}
VOXEL_SIZE_UM=${VOXEL_SIZE_UM:-25}
ANALYSIS=$RESCUE_ROOT/analysis_scripts
BED_DATA=$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data

case_specs=(
  "$RESCUE_ROOT/corrective_full_rerun_20260730/paper1_clogging_df0p1_ug0p5_n30000|14250000|16250000"
  "$RESCUE_ROOT/corrective_full_rerun_20260730/paper1_clogging_df0p2_ug0p5_n30000|8250000|9750000"
)

mkdir -p "$OUT_ROOT"
exec 8>"$OUT_ROOT/.temporal_extension.lock"
flock -n 8 || {
  echo temporal_extension_already_running >&2
  exit 75
}

task_file=$OUT_ROOT/tasks.tsv
: > "$task_file"
for spec in "${case_specs[@]}"; do
  IFS='|' read -r case_dir lower_exclusive upper_inclusive <<< "$spec"
  case_name=${case_dir##*/}
  while IFS= read -r dump_path; do
    name=${dump_path##*/}
    step=${name%.dump}
    step=${step##*_}
    if (( step > lower_exclusive && step <= upper_inclusive )); then
      printf '%s\t%s\t%s\n' "$case_name" "$step" "$dump_path" >> "$task_file"
    fi
  done < <(find "$case_dir" -maxdepth 1 -type f -name '*_type2_*.dump' | sort -V)
done

IFS=',' read -r -a cpu_list <<< "$CPUS"
worker_count=${#cpu_list[@]}
task_count=$(wc -l < "$task_file")
if [[ "$worker_count" -ne 20 || "$task_count" -ne 20 ]]; then
  printf 'expected_20_workers_and_20_frames workers=%s frames=%s\n' \
    "$worker_count" "$task_count" >&2
  exit 64
fi

printf 'started_at=%s\ntask_count=%s\nworker_count=%s\ncpus=%s\nvoxel_size_um=%s\nevidence_scope=extended_preterminal_diagnostic\nbase_scan_snapshot_count=125\n' \
  "$(date -Iseconds)" "$task_count" "$worker_count" "$CPUS" "$VOXEL_SIZE_UM" \
  > "$OUT_ROOT/run_metadata.txt"

run_one() {
  local cpu=$1
  local case_name=$2
  local step=$3
  local dump_path=$4
  local case_out=$OUT_ROOT/cases/$case_name/step_$step
  mkdir -p "$case_out"
  if [[ -s "$case_out/ct_topology_resolution.json" \
    && -s "$case_out/ct_grid_phase_sensitivity.json" ]]; then
    return 0
  fi
  taskset -c "$cpu" nice -n 15 python3 "$ANALYSIS/analyze_ct_topology_resolution.py" \
    --bed-data "$BED_DATA" \
    --fine-dump "$dump_path" \
    --case-label "${case_name}_step_${step}_extended_preterminal" \
    --voxel-sizes-um "$VOXEL_SIZE_UM" \
    --out "$case_out" > "$case_out/topology.log" 2> "$case_out/topology.err"
  taskset -c "$cpu" nice -n 15 python3 "$ANALYSIS/analyze_ct_grid_phase_sensitivity.py" \
    --bed-data "$BED_DATA" \
    --fine-dump "$dump_path" \
    --case-label "${case_name}_step_${step}_extended_preterminal" \
    --voxel-size-um "$VOXEL_SIZE_UM" \
    --reference-json "$case_out/ct_topology_resolution.json" \
    --out "$case_out" > "$case_out/grid_phase.log" 2> "$case_out/grid_phase.err"
  sha256sum \
    "$case_out/ct_topology_resolution.json" \
    "$case_out/ct_grid_phase_sensitivity.json" \
    > "$case_out/SHA256SUMS"
}

worker() {
  local worker_index=$1
  local cpu=$2
  local failures=0
  while IFS=$'\t' read -r case_name step dump_path; do
    if ! run_one "$cpu" "$case_name" "$step" "$dump_path"; then
      printf '%s\t%s\t%s\t%s\n' "$cpu" "$case_name" "$step" "$dump_path" \
        >> "$OUT_ROOT/failures.tsv"
      failures=$((failures + 1))
    fi
  done < <(awk -F '\t' -v worker_idx="$worker_index" -v count="$worker_count" \
    '((NR - 1) % count) == worker_idx' "$task_file")
  return "$failures"
}

rm -f "$OUT_ROOT/failures.tsv" "$OUT_ROOT/completion_summary.txt"
pids=()
for index in "${!cpu_list[@]}"; do
  worker "$index" "${cpu_list[$index]}" > "$OUT_ROOT/worker_${index}.log" 2>&1 &
  pids+=("$!")
done

failed_workers=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed_workers=$((failed_workers + 1))
  fi
done

complete_count=$(find "$OUT_ROOT/cases" -name ct_grid_phase_sensitivity.json -type f | wc -l)
printf 'completed_at=%s\ntask_count=%s\ncomplete_count=%s\nfailed_workers=%s\n' \
  "$(date -Iseconds)" "$task_count" "$complete_count" "$failed_workers" \
  > "$OUT_ROOT/completion_summary.txt"

if [[ "$failed_workers" -ne 0 || "$complete_count" -ne "$task_count" ]]; then
  exit 1
fi
