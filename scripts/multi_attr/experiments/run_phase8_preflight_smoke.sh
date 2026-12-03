#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: DATA_ROOT=/path/to/datasets [BUILD_DIR=/path/to/build] bash $0 RESULT_ROOT" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../.." && pwd)"
data_root="${DATA_ROOT:?set DATA_ROOT to the external Cell-DSG dataset root}"
build_dir="${BUILD_DIR:-$repo/build}"
result_root=$1
data="$data_root/sift1m/prepared/data.bin"
query="$data_root/sift1m/prepared/query.bin"
initial="$data_root/sift1m/pilot100k/initial_labels.bin"
remaining="$data_root/sift1m/pilot100k/remaining_labels.bin"
sidecar="$data_root/sift1m/pilot100k/dynamic_split.txt"
workload_generator="$build_dir/apps/generate_online_dynamic_workload"
method_runner="$build_dir/apps/run_online_dynamic_method"
for file in "$data" "$query" "$initial" "$remaining" "$sidecar" \
  "$result_root/workloads/uniform/attributes.bin" \
  "$result_root/workloads/zipf-0.75/attributes.bin"; do
  if [[ ! -r "$file" || ! -f "$file" ]]; then
    echo "Phase 8 preflight smoke is missing a readable input file: $file" >&2
    exit 2
  fi
done
if [[ ! -d "$result_root/frozen_formal_ranges" ]]; then
  echo "Phase 8 preflight smoke needs frozen reference ranges in $result_root/frozen_formal_ranges" >&2
  exit 2
fi
for executable in "$workload_generator" "$method_runner" /usr/bin/time; do
  if [[ ! -x "$executable" ]]; then
    echo "Phase 8 preflight smoke is missing an executable: $executable" >&2
    exit 2
  fi
done
git_commit="${GIT_COMMIT_OVERRIDE:-}"
if [[ -z "$git_commit" ]] && ! git_commit="$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null)"; then
  echo "Could not resolve the checkout HEAD. Set GIT_COMMIT_OVERRIDE to the commit being run." >&2
  exit 2
fi

mkdir -p "$result_root/smoke"
printf '%s\n' \
  'method,range_ratio,search_ef,candidate_pool_size,target_reached' \
  'cell,0.01,200,100,true' \
  'cell,0.08,200,100,true' \
  'cell,0.64,200,100,true' > "$result_root/smoke_matched_params.csv"

for distribution in uniform zipf-0.75; do
  directory="$result_root/smoke/$distribution"
  mkdir -p "$directory"
  "$workload_generator" \
    -dataset sift100k -N 100000 -dataset_path "$data" -query_path "$query" \
    -attrs_path "$result_root/workloads/$distribution/attributes.bin" \
    -attr_dim 3 -initial_labels_path "$initial" \
    -remaining_labels_path "$remaining" -split_sidecar_path "$sidecar" \
    -range_reference_mode generate \
    -range_generation_mode distribution_matched \
    -frozen_ranges_root "$result_root/frozen_formal_ranges" \
    -output_dir "$directory/workload" -query_num 6 \
    -test_query_count 4 -validation_query_count 2 -query_k 10 -seed 2025 \
    -initial_size 25000 -batch_size 5000 -max_batches 1 \
    -reference_query_count 200
  /usr/bin/time -v -o "$directory/resource.txt" \
    "$method_runner" \
    -method cell -dataset sift100k -N 100000 -dataset_path "$data" \
    -query_path "$query" \
    -attrs_path "$result_root/workloads/$distribution/attributes.bin" \
    -attr_dim 3 -initial_labels_path "$initial" \
    -remaining_labels_path "$remaining" -split_sidecar_path "$sidecar" \
    -workload_dir "$directory/workload" \
    -matched_params_path "$result_root/smoke_matched_params.csv" \
    -output_jsonl "$directory/cell.jsonl" -query_num 6 \
    -test_query_count 4 -validation_query_count 2 -query_k 10 -seed 2025 \
    -initial_size 25000 -batch_size 5000 -repeat 1 -repeat_seed 2025 \
    -git_commit "$git_commit" \
    -fixed_search_ef 200 -fixed_candidate_pool_size 100 \
    -warmup_query_count 0 -segments_per_attr 4 -min_cell_size 64 \
    -dsg_k 16 -dsg_ef_construction 200 -dsg_ef_max 500 -dsg_alpha 1.2 \
    -hnsw_M 16 -hnsw_ef_construction 200 -winfilter_min_node_size 64 \
    -max_batches 1
done

python3 "$script_dir/collect_phase8_smoke.py" \
  --smoke-root "$result_root/smoke" \
  --output "$result_root/smoke_results.csv"
