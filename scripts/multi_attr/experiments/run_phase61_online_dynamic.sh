#!/usr/bin/env bash
set -euo pipefail

die() {
  echo "phase61 runner error: $*" >&2
  exit 1
}

MODE="${MODE:-toy}"
BUILD_DIR="${BUILD_DIR:-build-phase61}"
RESULT_ROOT="${RESULT_ROOT:?RESULT_ROOT is required}"
DATASET="${DATASET:-deep}"
N="${N:-100000}"
DATASET_PATH="${DATASET_PATH:?DATASET_PATH is required}"
QUERY_PATH="${QUERY_PATH:?QUERY_PATH is required}"
ATTRS_PATH="${ATTRS_PATH:?ATTRS_PATH is required}"
INITIAL_LABELS_PATH="${INITIAL_LABELS_PATH:?INITIAL_LABELS_PATH is required}"
REMAINING_LABELS_PATH="${REMAINING_LABELS_PATH:?REMAINING_LABELS_PATH is required}"
SPLIT_SIDECAR_PATH="${SPLIT_SIDECAR_PATH:?SPLIT_SIDECAR_PATH is required}"
REFERENCE_RANGES_ROOT="${REFERENCE_RANGES_ROOT:?REFERENCE_RANGES_ROOT is required}"
ATTR_DIM="${ATTR_DIM:-3}"
QUERY_NUM="${QUERY_NUM:-1200}"
TEST_QUERY_COUNT="${TEST_QUERY_COUNT:-1000}"
VALIDATION_QUERY_COUNT="${VALIDATION_QUERY_COUNT:-200}"
REFERENCE_QUERY_COUNT="${REFERENCE_QUERY_COUNT:-$TEST_QUERY_COUNT}"
QUERY_K="${QUERY_K:-10}"
INITIAL_SIZE="${INITIAL_SIZE:-25000}"
BATCH_SIZE="${BATCH_SIZE:-5000}"
WORKLOAD_SEED="${WORKLOAD_SEED:-2025}"
REPEAT_SEEDS="${REPEAT_SEEDS:-2025}"
FIXED_SEARCH_EF="${FIXED_SEARCH_EF:-200}"
FIXED_CANDIDATE_POOL_SIZE="${FIXED_CANDIDATE_POOL_SIZE:-100}"
WARMUP_QUERY_COUNT="${WARMUP_QUERY_COUNT:-50}"
SEGMENTS_PER_ATTR="${SEGMENTS_PER_ATTR:-4}"
MIN_CELL_SIZE="${MIN_CELL_SIZE:-64}"
DSG_K="${DSG_K:-16}"
DSG_EF_CONSTRUCTION="${DSG_EF_CONSTRUCTION:-200}"
DSG_EF_MAX="${DSG_EF_MAX:-500}"
DSG_ALPHA="${DSG_ALPHA:-1.2}"
HNSW_M="${HNSW_M:-16}"
HNSW_EF_CONSTRUCTION="${HNSW_EF_CONSTRUCTION:-200}"
WINFILTER_MIN_NODE_SIZE="${WINFILTER_MIN_NODE_SIZE:-64}"
MAX_BATCHES="${MAX_BATCHES:-0}"
SKIP_TUNING="${SKIP_TUNING:-0}"
SKIP_PLOTS="${SKIP_PLOTS:-0}"
PLOT_PYTHON="${PLOT_PYTHON:-python3}"
PLOT_PYTHONPATH="${PLOT_PYTHONPATH:-}"
KNOWN_MAX_RSS_KIB="${KNOWN_MAX_RSS_KIB:-11725236}"
MIN_DISK_FREE_GIB="${MIN_DISK_FREE_GIB:-30}"

[[ "$MODE" == "toy" || "$MODE" == "deep-smoke" || "$MODE" == "formal" ]] ||
  die "MODE must be toy, deep-smoke, or formal"
[[ "$MAX_BATCHES" =~ ^[0-9]+$ ]] || die "MAX_BATCHES must be a non-negative integer"
[[ "$SKIP_TUNING" == "0" || "$SKIP_TUNING" == "1" ]] ||
  die "SKIP_TUNING must be 0 or 1"
if [[ "$MODE" == "formal" && "$SKIP_TUNING" == "1" ]]; then
  die "formal mode cannot skip recall-matched tuning"
fi
if [[ "$MAX_BATCHES" -gt 0 && "$SKIP_TUNING" != "1" ]]; then
  die "partial-checkpoint smoke requires SKIP_TUNING=1"
fi
[[ ! -e "$RESULT_ROOT" ]] || die "RESULT_ROOT exists; refusing overwrite"
for path in "$DATASET_PATH" "$QUERY_PATH" "$ATTRS_PATH" \
  "$INITIAL_LABELS_PATH" "$REMAINING_LABELS_PATH" "$SPLIT_SIDECAR_PATH"; do
  [[ -f "$path" ]] || die "missing input file: $path"
done
[[ -d "$REFERENCE_RANGES_ROOT" ]] ||
  die "missing reference range root: $REFERENCE_RANGES_ROOT"

WORKLOAD_EXE="$BUILD_DIR/apps/generate_online_dynamic_workload"
TUNE_EXE="$BUILD_DIR/apps/tune_online_dynamic_method"
METHOD_EXE="$BUILD_DIR/apps/run_online_dynamic_method"
for executable in "$WORKLOAD_EXE" "$TUNE_EXE" "$METHOD_EXE"; do
  [[ -x "$executable" ]] || die "missing executable: $executable"
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TUNE_SELECTOR="$SCRIPT_DIR/tune_phase61_online_dynamic.py"
COLLECTOR="$SCRIPT_DIR/collect_phase61_online_dynamic.py"
RESOURCE_CHECK="$SCRIPT_DIR/check_phase61_resources.py"
AGGREGATOR="$SCRIPT_DIR/../../../analysis/phase61/aggregate_online_dynamic.py"
PLOTTER="$SCRIPT_DIR/../../../analysis/phase61/plot_online_dynamic.py"
EVIDENCE="$SCRIPT_DIR/../../../analysis/phase61/build_online_evidence.py"
for script in "$TUNE_SELECTOR" "$COLLECTOR" "$RESOURCE_CHECK" \
  "$AGGREGATOR" "$PLOTTER" "$EVIDENCE"; do
  [[ -f "$script" ]] || die "missing script: $script"
done

PARENT="$(dirname "$RESULT_ROOT")"
mkdir -p "$PARENT"
STAGING="$(mktemp -d "$PARENT/.$(basename "$RESULT_ROOT").staging.XXXXXX")"
SUCCESS=0
cleanup() {
  local status=$?
  if [[ "$SUCCESS" -eq 0 && -d "$STAGING" ]]; then
    local failed="${RESULT_ROOT}.failed.$(date +%Y%m%dT%H%M%S)"
    mv "$STAGING" "$failed" || true
    echo "phase61 runner preserved failure artifacts: $failed" >&2
  fi
  exit "$status"
}
trap cleanup EXIT

mkdir -p "$STAGING"/{logs,raw,tuning_raw}
if [[ -n "${GIT_COMMIT_OVERRIDE:-}" ]]; then
  GIT_COMMIT="$GIT_COMMIT_OVERRIDE"
else
  GIT_COMMIT="$(git rev-parse HEAD)"
fi
printf '%q ' "$0" "$@" > "$STAGING/commands.sh"
printf '\n' >> "$STAGING/commands.sh"

cat > "$STAGING/config.yaml" <<EOF
mode: "$MODE"
dataset: "$DATASET"
point_count: $N
dataset_path: "$DATASET_PATH"
query_path: "$QUERY_PATH"
attributes_path: "$ATTRS_PATH"
initial_labels_path: "$INITIAL_LABELS_PATH"
remaining_labels_path: "$REMAINING_LABELS_PATH"
split_sidecar_path: "$SPLIT_SIDECAR_PATH"
reference_ranges_root: "$REFERENCE_RANGES_ROOT"
attr_dim: $ATTR_DIM
query_num: $QUERY_NUM
test_query_count: $TEST_QUERY_COUNT
validation_query_count: $VALIDATION_QUERY_COUNT
reference_query_count: $REFERENCE_QUERY_COUNT
query_k: $QUERY_K
initial_size: $INITIAL_SIZE
batch_size: $BATCH_SIZE
max_batches: $MAX_BATCHES
workload_seed: $WORKLOAD_SEED
repeat_seeds: "$REPEAT_SEEDS"
fixed_search_ef: $FIXED_SEARCH_EF
fixed_candidate_pool_size: $FIXED_CANDIDATE_POOL_SIZE
warmup_query_count: $WARMUP_QUERY_COUNT
segments_per_attr: $SEGMENTS_PER_ATTR
min_cell_size: $MIN_CELL_SIZE
dsg_k: $DSG_K
dsg_ef_construction: $DSG_EF_CONSTRUCTION
dsg_ef_max: $DSG_EF_MAX
dsg_alpha: $DSG_ALPHA
hnsw_m: $HNSW_M
hnsw_ef_construction: $HNSW_EF_CONSTRUCTION
winfilter_min_node_size: $WINFILTER_MIN_NODE_SIZE
skip_tuning: $SKIP_TUNING
git_commit: "$GIT_COMMIT"
build_dir: "$BUILD_DIR"
EOF

write_environment() {
  python3 - "$STAGING/environment.json" "$MODE" "$BUILD_DIR" "$GIT_COMMIT" <<'PY'
import json, os, platform, subprocess, sys

def command_version(command):
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT
        ).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None

cpu = None
try:
    for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
        if line.lower().startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
except OSError:
    pass
memory = {}
try:
    for line in open("/proc/meminfo", encoding="utf-8"):
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key] = value.strip()
except OSError:
    pass
payload = {
    "mode": sys.argv[2],
    "build_dir": sys.argv[3],
    "git_commit": sys.argv[4],
    "platform": platform.platform(),
    "kernel": platform.release(),
    "python": platform.python_version(),
    "cmake": command_version(["cmake", "--version"]),
    "cxx": command_version(["c++", "--version"]),
    "cpu": cpu,
    "memory": memory,
    "environment": {
        key: os.environ.get(key)
        for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
        )
    },
}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
    handle.write("\n")
PY
}

TOTAL_BATCHES=$(((N - INITIAL_SIZE) / BATCH_SIZE))
if [[ "$MAX_BATCHES" -gt "$TOTAL_BATCHES" ]]; then
  die "MAX_BATCHES exceeds the full insertion schedule"
fi
ACTIVE_BATCHES="$TOTAL_BATCHES"
MAX_BATCH_ARGS=()
if [[ "$MAX_BATCHES" -gt 0 ]]; then
  ACTIVE_BATCHES="$MAX_BATCHES"
  MAX_BATCH_ARGS=(-max_batches "$MAX_BATCHES")
fi
ACTIVE_FINAL_SIZE=$((INITIAL_SIZE + ACTIVE_BATCHES * BATCH_SIZE))

set +e
python3 "$RESOURCE_CHECK" \
  --known-peak-rss-kib "$KNOWN_MAX_RSS_KIB" \
  --safety-factor 1.5 \
  --disk-path "$PARENT" \
  --min-disk-free-gib "$MIN_DISK_FREE_GIB" \
  --output "$STAGING/resource_preflight.json"
RESOURCE_STATUS=$?
set -e
if [[ "$MODE" == "formal" && "$RESOURCE_STATUS" -ne 0 ]]; then
  write_environment
  printf '{"completion_status":"BLOCKED","reason":"resource_gate"}\n' \
    > "$STAGING/completion_status.json"
  cat > "$STAGING/README.md" <<'EOF'
# Phase 6.1 online dynamic experiment

Completion status: **BLOCKED**.

The formal run did not start because the mandatory memory/disk resource gate
failed. No tuning, method run, aggregate, figure, table, or paper claim was
published from this blocked attempt. See `resource_preflight.json` and
`failure_log.md`.
EOF
  cat > "$STAGING/failure_log.md" <<'EOF'
# Failure log

The formal experiment was intentionally blocked before workload generation and
method execution because the required 1.5x known-peak resource safety margin
was not available. This is a preflight block, not an algorithm failure.
EOF
  python3 - "$STAGING" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = {}
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "manifest.json":
        manifest[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
(root / "manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
)
PY
  mv "$STAGING" "$RESULT_ROOT"
  SUCCESS=1
  echo "Phase 6.1 formal run blocked by resource gate: $RESULT_ROOT" >&2
  exit 2
fi

"$WORKLOAD_EXE" \
  -dataset "$DATASET" -N "$N" \
  -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" \
  -attrs_path "$ATTRS_PATH" -attr_dim "$ATTR_DIM" \
  -initial_labels_path "$INITIAL_LABELS_PATH" \
  -remaining_labels_path "$REMAINING_LABELS_PATH" \
  -split_sidecar_path "$SPLIT_SIDECAR_PATH" \
  -reference_ranges_root "$REFERENCE_RANGES_ROOT" \
  -output_dir "$STAGING/workload" -query_num "$QUERY_NUM" \
  -test_query_count "$TEST_QUERY_COUNT" \
  -validation_query_count "$VALIDATION_QUERY_COUNT" \
  -reference_query_count "$REFERENCE_QUERY_COUNT" \
  -query_k "$QUERY_K" -seed "$WORKLOAD_SEED" \
  -initial_size "$INITIAL_SIZE" -batch_size "$BATCH_SIZE" \
  "${MAX_BATCH_ARGS[@]}" \
  > "$STAGING/logs/workload.log" 2>&1

python3 - "$STAGING/trial_budgets.csv" "$N" "$QUERY_K" \
  "$FIXED_SEARCH_EF" "$FIXED_CANDIDATE_POOL_SIZE" <<'PY'
import csv, sys
out, n, k, fixed_ef, fixed_pool = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
    int(sys.argv[4]), int(sys.argv[5])
)
efs = sorted(set((fixed_ef, 100, 200, 400, 800, 1600, 3200, 6400)))
pools = sorted(set((fixed_pool, 100, 200, 400, 800, 1600, 3200, 6400, 10000)))
with open(out, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(("search_ef", "candidate_pool_size"))
    for ef in efs:
        for pool in pools:
            if k <= pool <= n and pool <= ef:
                writer.writerow((ef, pool))
PY

if [[ "$SKIP_TUNING" == "0" ]]; then
  TUNE_INPUTS=()
  for method in cell hnsw primary winfilter; do
    trials="$STAGING/tuning_raw/${method}.csv"
    /usr/bin/time -v -o "$STAGING/logs/tune_${method}.resource.txt" \
      "$TUNE_EXE" \
      -method "$method" -dataset "$DATASET" -N "$N" \
      -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" \
      -attrs_path "$ATTRS_PATH" -attr_dim "$ATTR_DIM" \
      -workload_dir "$STAGING/workload" \
      -trials_path "$STAGING/trial_budgets.csv" -output_csv "$trials" \
      -query_num "$QUERY_NUM" -test_query_count "$TEST_QUERY_COUNT" \
      -validation_query_count "$VALIDATION_QUERY_COUNT" -query_k "$QUERY_K" \
      -seed "$WORKLOAD_SEED" -warmup_query_count "$WARMUP_QUERY_COUNT" \
      -segments_per_attr "$SEGMENTS_PER_ATTR" \
      -min_cell_size "$MIN_CELL_SIZE" -dsg_k "$DSG_K" \
      -dsg_ef_construction "$DSG_EF_CONSTRUCTION" \
      -dsg_ef_max "$DSG_EF_MAX" -dsg_alpha "$DSG_ALPHA" \
      -hnsw_M "$HNSW_M" -hnsw_ef_construction "$HNSW_EF_CONSTRUCTION" \
      -winfilter_min_node_size "$WINFILTER_MIN_NODE_SIZE" \
      > "$STAGING/logs/tune_${method}.stdout.log" \
      2> "$STAGING/logs/tune_${method}.stderr.log"
    TUNE_INPUTS+=("$trials")
  done
  python3 "$TUNE_SELECTOR" --input-csv "${TUNE_INPUTS[@]}" \
    --output-dir "$STAGING/tuning"
else
  mkdir -p "$STAGING/tuning"
  python3 - "$STAGING/tuning" "$FIXED_SEARCH_EF" \
    "$FIXED_CANDIDATE_POOL_SIZE" <<'PY'
import csv, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
ef, pool = map(int, sys.argv[2:])
rows = [
    {
        "method": method,
        "range_ratio": ratio,
        "search_ef": ef,
        "candidate_pool_size": pool,
        "target_reached": "false",
    }
    for method in ("cell", "hnsw", "primary", "winfilter")
    for ratio in ("0.01", "0.08", "0.64")
]
fields = (
    "method", "range_ratio", "search_ef",
    "candidate_pool_size", "target_reached",
)
with (root / "selected_params.csv").open(
    "w", newline="", encoding="utf-8"
) as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
(root / "selected_params.json").write_text(
    json.dumps(rows, indent=2) + "\n", encoding="utf-8"
)
(root / "all_trials.csv").write_text(
    "method,range_ratio,search_ef,candidate_pool_size,trial_repeat,"
    "recall,complete_query_ratio,query_qps,query_time_ms\n",
    encoding="utf-8",
)
(root / "tuning_report.md").write_text(
    "# Phase 6.1 smoke-only parameters\n\n"
    "Recall-matched tuning was intentionally skipped. The fixed budget is "
    "reused only to exercise the recall-matched record path; every row is "
    "marked target_reached=false and must not be used as formal matched "
    "evidence.\n",
    encoding="utf-8",
)
PY
fi

DATASET_SHA="$(sha256sum "$DATASET_PATH" | awk '{print $1}')"
QUERY_SHA="$(sha256sum "$QUERY_PATH" | awk '{print $1}')"
ATTRS_SHA="$(sha256sum "$ATTRS_PATH" | awk '{print $1}')"
INITIAL_SHA="$(sha256sum "$INITIAL_LABELS_PATH" | awk '{print $1}')"
REMAINING_SHA="$(sha256sum "$REMAINING_LABELS_PATH" | awk '{print $1}')"
GT_SHA="$(sha256sum "$STAGING/workload/online_groundtruth.odgt" | awk '{print $1}')"

python3 - "$STAGING/run_config.json" "$GIT_COMMIT" "$REPEAT_SEEDS" \
  "$INITIAL_SIZE" "$BATCH_SIZE" "$ACTIVE_FINAL_SIZE" "$TEST_QUERY_COUNT" \
  "$FIXED_SEARCH_EF" "$FIXED_CANDIDATE_POOL_SIZE" \
  "$DATASET_SHA" "$QUERY_SHA" "$ATTRS_SHA" "$INITIAL_SHA" "$REMAINING_SHA" \
  "$GT_SHA" <<'PY'
import json, sys
(path, commit, seeds, initial, batch, final, queries, ef, pool,
 dataset_sha, query_sha, attrs_sha, initial_sha, remaining_sha, gt_sha) = sys.argv[1:]
initial, batch, final = map(int, (initial, batch, final))
config = {
  "format_version": 1,
  "git_commit": commit,
  "repeat_seeds": [int(x) for x in seeds.split()],
  "methods": ["cell", "hnsw", "primary", "winfilter-p1",
              "winfilter-p3", "winfilter-p5"],
  "initial_size": initial,
  "batch_size": batch,
  "final_size": final,
  "checkpoint_sizes": list(range(initial, final + 1, batch)),
  "range_ratios": [0.01, 0.08, 0.64],
  "budget_modes": ["fixed", "recall_matched"],
  "test_query_count": int(queries),
  "fixed_search_ef": int(ef),
  "fixed_candidate_pool_size": int(pool),
  "dataset_sha256": dataset_sha,
  "query_sha256": query_sha,
  "attrs_sha256": attrs_sha,
  "initial_sha256": initial_sha,
  "remaining_sha256": remaining_sha,
  "groundtruth_sha256": gt_sha,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
    handle.write("\n")
PY

read -r -a SEEDS <<< "$REPEAT_SEEDS"
METHODS=(cell hnsw primary winfilter-p1 winfilter-p3 winfilter-p5)
for repeat_index in "${!SEEDS[@]}"; do
  repeat=$((repeat_index + 1))
  repeat_dir="$STAGING/raw/repeat_$(printf '%02d' "$repeat")"
  log_dir="$STAGING/logs/repeat_$(printf '%02d' "$repeat")"
  mkdir -p "$repeat_dir" "$log_dir"
  offset=$((repeat_index % ${#METHODS[@]}))
  for ((position=0; position<${#METHODS[@]}; ++position)); do
    method="${METHODS[$(((position + offset) % ${#METHODS[@]}))]}"
    output="$repeat_dir/${method}.jsonl"
    /usr/bin/time -v -o "$log_dir/${method}.resource.txt" \
      "$METHOD_EXE" \
      -method "$method" -dataset "$DATASET" -N "$N" \
      -dataset_path "$DATASET_PATH" -query_path "$QUERY_PATH" \
      -attrs_path "$ATTRS_PATH" -attr_dim "$ATTR_DIM" \
      -initial_labels_path "$INITIAL_LABELS_PATH" \
      -remaining_labels_path "$REMAINING_LABELS_PATH" \
      -split_sidecar_path "$SPLIT_SIDECAR_PATH" \
      -workload_dir "$STAGING/workload" \
      -matched_params_path "$STAGING/tuning/selected_params.csv" \
      -output_jsonl "$output" -query_num "$QUERY_NUM" \
      -test_query_count "$TEST_QUERY_COUNT" \
      -validation_query_count "$VALIDATION_QUERY_COUNT" -query_k "$QUERY_K" \
      -seed "${SEEDS[$repeat_index]}" -initial_size "$INITIAL_SIZE" \
      -batch_size "$BATCH_SIZE" -repeat "$repeat" \
      -fixed_search_ef "$FIXED_SEARCH_EF" \
      -fixed_candidate_pool_size "$FIXED_CANDIDATE_POOL_SIZE" \
      -warmup_query_count "$WARMUP_QUERY_COUNT" \
      -segments_per_attr "$SEGMENTS_PER_ATTR" \
      -min_cell_size "$MIN_CELL_SIZE" -dsg_k "$DSG_K" \
      -dsg_ef_construction "$DSG_EF_CONSTRUCTION" \
      -dsg_ef_max "$DSG_EF_MAX" -dsg_alpha "$DSG_ALPHA" \
      -hnsw_M "$HNSW_M" -hnsw_ef_construction "$HNSW_EF_CONSTRUCTION" \
      -winfilter_min_node_size "$WINFILTER_MIN_NODE_SIZE" \
      "${MAX_BATCH_ARGS[@]}" \
      > "$log_dir/${method}.stdout.log" \
      2> "$log_dir/${method}.stderr.log"
  done
done

python3 "$COLLECTOR" \
  --run-config "$STAGING/run_config.json" --raw-dir "$STAGING/raw" \
  --selected-params "$STAGING/tuning/selected_params.csv" \
  --output-csv "$STAGING/raw/checkpoint_metrics.csv" \
  --output-jsonl "$STAGING/raw/checkpoint_metrics.jsonl"
python3 "$AGGREGATOR" --result-dir "$STAGING"
if [[ "$SKIP_PLOTS" == "0" ]]; then
  PYTHONPATH="$PLOT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" \
    "$PLOT_PYTHON" -c "import matplotlib" ||
    die "Matplotlib is unavailable for Phase 6.1 figure generation"
  PYTHONPATH="$PLOT_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" \
    "$PLOT_PYTHON" "$PLOTTER" --result-dir "$STAGING"
fi

write_environment
printf '{"completion_status":"SUCCESS"}\n' > "$STAGING/completion_status.json"
if [[ "$SKIP_PLOTS" == "0" ]]; then
  # Generate the evidence manifest last so it covers environment and completion
  # metadata in addition to the tables and figures.
  python3 "$EVIDENCE" --result-dir "$STAGING"
fi
mv "$STAGING" "$RESULT_ROOT"
SUCCESS=1
trap - EXIT
echo "Phase 6.1 runner completed: $RESULT_ROOT"
