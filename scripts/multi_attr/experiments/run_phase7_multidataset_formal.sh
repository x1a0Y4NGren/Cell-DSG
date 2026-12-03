#!/usr/bin/env bash
set -euo pipefail

die() {
  echo "phase7 formal runner error: $*" >&2
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:?RESULT_ROOT is required}"
SIFT_CONFIG="${SIFT_CONFIG:?SIFT_CONFIG is required}"
GIST_CONFIG="${GIST_CONFIG:?GIST_CONFIG is required}"
THREAD_COUNT="${THREAD_COUNT:?THREAD_COUNT is required}"
FROZEN_EXPERIMENT_COMMIT="${FROZEN_EXPERIMENT_COMMIT:?FROZEN_EXPERIMENT_COMMIT is required}"
CHILD_RUNNER="${PHASE7_CHILD_RUNNER:-$SCRIPT_DIR/run_phase61_online_dynamic.sh}"
AGGREGATOR="${PHASE7_FORMAL_AGGREGATOR:-$REPO_ROOT/analysis/phase7/aggregate_multidataset_formal.py}"
PLOTTER="${PHASE7_FORMAL_PLOTTER:-$REPO_ROOT/analysis/phase7/plot_multidataset_formal.py}"
RESOURCE_GATE="${PHASE7_RESOURCE_GATE:-$SCRIPT_DIR/check_phase7_method_resources.py}"
PROCESS_MONITOR="${PHASE7_PROCESS_MONITOR:-$SCRIPT_DIR/monitor_phase7_formal_process.py}"
DATA_VALIDATOR="${PHASE7_DATA_VALIDATOR:-$REPO_ROOT/scripts/datasets/validate_multidataset_formal.py}"
PILOT_RESULT_ROOT="${PHASE7_PILOT_RESULT_ROOT:-$REPO_ROOT/results/phase7-multidataset-pilot-001}"
MIN_DISK_FREE_GIB="${MIN_DISK_FREE_GIB:-30}"
DRY_RUN="${DRY_RUN:-0}"
SEEDS=(2025 2026 2027 2028 2029)
METHODS=(cell hnsw primary winfilter-p1)

[[ "$THREAD_COUNT" =~ ^[1-9][0-9]*$ ]] || die "THREAD_COUNT must be positive"
[[ "$DRY_RUN" == "0" || "$DRY_RUN" == "1" ]] || die "DRY_RUN must be 0 or 1"
[[ "$FROZEN_EXPERIMENT_COMMIT" =~ ^[0-9a-f]{40}$ ]] ||
  die "invalid frozen experiment commit"
[[ ! -e "$RESULT_ROOT" ]] || die "RESULT_ROOT exists; refusing overwrite: $RESULT_ROOT"
for path in "$SIFT_CONFIG" "$GIST_CONFIG" "$CHILD_RUNNER" \
  "$AGGREGATOR" "$PLOTTER" "$RESOURCE_GATE" "$DATA_VALIDATOR"; do
  [[ -f "$path" ]] || die "missing required file: $path"
done
[[ -f "$PROCESS_MONITOR" ]] || die "missing required file: $PROCESS_MONITOR"

actual_commit() {
  if [[ "${PHASE7_TEST_MODE:-0}" == "1" ]]; then
    printf '%s' "${PHASE7_TEST_ACTUAL_COMMIT:-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}"
  else
    git -C "$REPO_ROOT" rev-parse HEAD
  fi
}

check_frozen_state() {
  local observed
  observed="$(actual_commit)"
  [[ "$observed" == "$FROZEN_EXPERIMENT_COMMIT" ]] ||
    die "frozen commit mismatch: expected $FROZEN_EXPERIMENT_COMMIT observed $observed"
  if [[ "${PHASE7_TEST_MODE:-0}" != "1" ]]; then
    git -C "$REPO_ROOT" diff --quiet -- || die "source changed after frozen commit"
    git -C "$REPO_ROOT" diff --cached --quiet -- ||
      die "staged source changed after frozen commit"
  fi
}

read_config_value() {
  local config="$1" name="$2"
  (
    set -a
    source "$config"
    set +a
    printf '%s' "${!name-}"
  )
}

run_tool() {
  local tool="$1"
  shift
  if [[ "$tool" == *.py ]]; then
    python3 "$tool" "$@"
  else
    "$tool" "$@"
  fi
}

validate_config() {
  local config="$1" dataset="$2" observed manifest
  observed="$(read_config_value "$config" DATASET)"
  [[ "$observed" == "$dataset" ]] || die "$config DATASET must be $dataset"
  observed="$(read_config_value "$config" RUN_METHODS)"
  [[ "$observed" == "cell hnsw primary winfilter-p1" ]] ||
    die "$config must select exactly the approved four methods"
  observed="$(read_config_value "$config" REPEAT_SEEDS)"
  [[ "$observed" == "2025 2026 2027 2028 2029" ]] ||
    die "$config must contain exactly repeat seeds 2025--2029"
  observed="$(read_config_value "$config" WORKLOAD_SEED)"
  [[ "$observed" == "2025" ]] || die "$config WORKLOAD_SEED must remain 2025"
  observed="$(read_config_value "$config" RANGE_REFERENCE_MODE)"
  [[ "$observed" == "generate" ]] || die "$config must use generated ranges"
  for pair in N:100000 INITIAL_SIZE:25000 BATCH_SIZE:5000 \
    FIXED_SEARCH_EF:200 FIXED_CANDIDATE_POOL_SIZE:100 SEGMENTS_PER_ATTR:4 \
    MIN_CELL_SIZE:64 DSG_K:16 DSG_EF_CONSTRUCTION:200 DSG_EF_MAX:500 \
    DSG_ALPHA:1.2 QUERY_K:10 SKIP_PLOTS:1; do
    local name="${pair%%:*}" expected="${pair#*:}"
    observed="$(read_config_value "$config" "$name")"
    [[ "$observed" == "$expected" ]] ||
      die "$config $name must be $expected, observed $observed"
  done
  manifest="$(read_config_value "$config" DATASET_MANIFEST)"
  [[ -f "$manifest" ]] || die "missing dataset manifest: $manifest"
}

check_frozen_state
validate_config "$SIFT_CONFIG" sift100k
validate_config "$GIST_CONFIG" gist100k
for dataset in sift100k gist100k; do
  [[ -f "$PILOT_RESULT_ROOT/$dataset/workload/workload_manifest.json" ]] ||
    die "missing Pilot workload manifest for $dataset"
done

if [[ "$DRY_RUN" == "1" ]]; then
  for dataset in sift100k gist100k; do
    for seed in "${SEEDS[@]}"; do
      for method in "${METHODS[@]}"; do
        printf '%s seed=%s method=%s commit=%s threads=%s\n' \
          "$dataset" "$seed" "$method" "$FROZEN_EXPERIMENT_COMMIT" "$THREAD_COUNT"
      done
    done
  done
  exit 0
fi

PARENT="$(dirname "$RESULT_ROOT")"
mkdir -p "$PARENT"
DATA_OUTPUT="$PARENT/.$(basename "$RESULT_ROOT").data-preflight.json"
set +e
run_tool "$DATA_VALIDATOR" \
  --dataset-manifest "$(read_config_value "$SIFT_CONFIG" DATASET_MANIFEST)" \
  --download-manifest "${DATA_ROOT:?DATA_ROOT is required}/sift1m/raw/download_manifest.json" \
  --archive "$DATA_ROOT/downloads/sift.tar.gz" \
  --dataset-manifest "$(read_config_value "$GIST_CONFIG" DATASET_MANIFEST)" \
  --download-manifest "$DATA_ROOT/gist1m/raw/download_manifest.json" \
  --archive "$DATA_ROOT/downloads/gist.tar.gz" --output "$DATA_OUTPUT"
DATA_STATUS=$?
set -e
if [[ "$DATA_STATUS" -ne 0 ]]; then
  [[ ! -f "$DATA_OUTPUT" ]] || mv "$DATA_OUTPUT" "${RESULT_ROOT}.blocked-data.json"
  die "dataset hash/shape gate blocked the formal experiment"
fi
STAGING="$(mktemp -d "$PARENT/.$(basename "$RESULT_ROOT").staging.XXXXXX")"
SUCCESS=0
cleanup() {
  local status=$?
  if [[ "$SUCCESS" -eq 0 && -d "$STAGING" ]]; then
    local failed="${RESULT_ROOT}.failed.$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$STAGING" "$failed" || true
    echo "phase7 formal runner preserved failure artifacts: $failed" >&2
  fi
  exit "$status"
}
trap cleanup EXIT

mkdir -p "$STAGING/datasets" "$STAGING/sift100k/raw" "$STAGING/gist100k/raw" \
  "$STAGING/resource_gates" "$STAGING/monitoring"
[[ ! -f "$DATA_OUTPUT" ]] || mv "$DATA_OUTPUT" "$STAGING/dataset_preflight.json"
printf '%s\n' "$FROZEN_EXPERIMENT_COMMIT" > "$STAGING/frozen_commit.txt"
cp "$(read_config_value "$SIFT_CONFIG" DATASET_MANIFEST)" \
  "$STAGING/datasets/sift100k_manifest.json"
cp "$(read_config_value "$GIST_CONFIG" DATASET_MANIFEST)" \
  "$STAGING/datasets/gist100k_manifest.json"
for dataset in sift100k gist100k; do
  cp "$PILOT_RESULT_ROOT/$dataset/workload/workload_manifest.json" \
    "$STAGING/datasets/${dataset}_pilot_workload_manifest.json"
done
cp "$DATA_ROOT/sift1m/raw/download_manifest.json" \
  "$STAGING/datasets/sift1m_download_manifest.json"
cp "$DATA_ROOT/gist1m/raw/download_manifest.json" \
  "$STAGING/datasets/gist1m_download_manifest.json"
cp "$DATA_ROOT/sift1m/prepared/conversion_manifest.json" \
  "$STAGING/datasets/sift100k_conversion_manifest.json"
cp "$DATA_ROOT/gist1m/prepared/conversion_manifest.json" \
  "$STAGING/datasets/gist100k_conversion_manifest.json"

set +e
run_tool "$RESOURCE_GATE" table --pilot-result-root "$PILOT_RESULT_ROOT" \
  --output "$STAGING/resource_gate_table.csv"
TABLE_STATUS=$?
set -e
[[ "$TABLE_STATUS" -eq 0 || "$TABLE_STATUS" -eq 2 ]] ||
  die "could not build Pilot resource gate table"

START_TIME_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$STAGING/commands.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
# Frozen commit: $FROZEN_EXPERIMENT_COMMIT
# Thread count: $THREAD_COUNT
EOF

python3 - "$STAGING/run_config.json" "$FROZEN_EXPERIMENT_COMMIT" \
  "$THREAD_COUNT" "$START_TIME_UTC" <<'PY'
import json, sys
path, commit, threads, started = sys.argv[1:]
payload = {
    "format_version": 1,
    "frozen_experiment_commit": commit,
    "datasets": ["sift100k", "gist100k"],
    "methods": ["cell", "hnsw", "primary", "winfilter-p1"],
    "method_order": ["cell", "hnsw", "primary", "winfilter-p1"],
    "repeat_seeds": [2025, 2026, 2027, 2028, 2029],
    "workload_seed": 2025,
    "attribute_seed": 2025,
    "test_recall_tolerance": 0.005,
    "thread_count": int(threads),
    "execution_order": "dataset -> repeat seed -> method",
    "resource_gate_scope": "per dataset/method before every seed child",
    "resource_formula": "max(ceil(pilot_peak_rss_bytes*1.20), pilot_peak_rss_bytes+2GiB)",
    "process_concurrency": 1,
    "start_time_utc": started,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
    handle.write("\n")
PY

python3 - "$STAGING/environment.json" "$FROZEN_EXPERIMENT_COMMIT" \
  "$THREAD_COUNT" "$START_TIME_UTC" <<'PY'
import json, os, platform, subprocess, sys
def output(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
memory = {}
try:
    for line in open("/proc/meminfo", encoding="utf-8"):
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key] = value.strip()
except OSError:
    pass
payload = {
    "format_version": 1, "git_commit": sys.argv[2],
    "thread_count": int(sys.argv[3]), "OMP_NUM_THREADS": int(sys.argv[3]),
    "start_time_utc": sys.argv[4], "platform": platform.platform(),
    "kernel": platform.release(), "python": platform.python_version(),
    "cpu_count": os.cpu_count(), "load_average": list(os.getloadavg()),
    "memory": memory, "disk": output(["df", "-B1", "."]),
    "heavy_process_snapshot": output([
        "ps", "-eo", "pid,comm,%cpu,%mem,rss", "--sort=-%cpu"
    ]),
}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
    handle.write("\n")
PY

FAILURES=()
run_child() {
  local config="$1" dataset="$2" seed="$3" method="$4"
  local output="$STAGING/$dataset/raw/seed_$seed/$method"
  local key="${dataset}_seed_${seed}_${method}"
  local gate_output="$STAGING/resource_gates/${key}.json"
  local monitor_output="$STAGING/monitoring/${key}.json"
  local vmstat_output="$STAGING/monitoring/${key}.vmstat.log"
  local required_memory pre_available resource_violation
  mkdir -p "$(dirname "$output")"
  check_frozen_state
  printf 'set -a; source %q; set +a; RUN_METHODS=%q REPEAT_SEEDS=%q TUNING_SEED=%q OMP_NUM_THREADS=%q RESULT_ROOT=%q GIT_COMMIT_OVERRIDE=%q bash %q\n' \
    "$config" "$method" "$seed" "$seed" "$THREAD_COUNT" "$output" \
    "$FROZEN_EXPERIMENT_COMMIT" "$CHILD_RUNNER" >> "$STAGING/commands.sh"

  set +e
  (
    set -a
    source "$config"
    set +a
    export RUN_METHODS="$method"
    export REPEAT_SEEDS="$seed"
    run_tool "$RESOURCE_GATE" gate \
      --pilot-result-root "$PILOT_RESULT_ROOT" --dataset "$dataset" \
      --method "$method" --disk-path "$PARENT" \
      --min-disk-free-gib "$MIN_DISK_FREE_GIB" --output "$gate_output"
  )
  local gate_status=$?
  set -e
  if [[ "$gate_status" -ne 0 ]]; then
    die "per-method resource gate blocked $dataset seed=$seed method=$method"
  fi
  required_memory="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["RequiredMemoryBytes"])' "$gate_output")"
  pre_available="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["CurrentAvailableMemoryBytes"])' "$gate_output")"

  set +e
  (
    set -a
    source "$config"
    set +a
    export RUN_METHODS="$method"
    export REPEAT_SEEDS="$seed"
    export TUNING_SEED="$seed"
    export SKIP_PLOTS=1
    export RESULT_ROOT="$output"
    export THREAD_COUNT
    export OMP_NUM_THREADS="$THREAD_COUNT"
    export GIT_COMMIT_OVERRIDE="$FROZEN_EXPERIMENT_COMMIT"
    run_tool "$PROCESS_MONITOR" \
      --report "$monitor_output" --vmstat-log "$vmstat_output" \
      --required-memory-bytes "$required_memory" \
      --pre-available-bytes "$pre_available" \
      --required-output "$output/completion_status.json" \
      --required-output "$output/logs/repeat_01/$method.resource.txt" \
      -- bash "$CHILD_RUNNER"
  )
  local status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then
    resource_violation="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1])).get("resource_violation", True)).lower())' "$monitor_output" 2>/dev/null || printf true)"
    if [[ "$resource_violation" == true ]]; then
      die "runtime resource monitor blocked $dataset seed=$seed method=$method"
    fi
    FAILURES+=("$dataset,$seed,$method,exit_$status")
    return
  fi
  [[ -f "$output/completion_status.json" ]] ||
    FAILURES+=("$dataset,$seed,$method,missing_completion")
  [[ -s "$output/logs/repeat_01/$method.resource.txt" ]] ||
    FAILURES+=("$dataset,$seed,$method,missing_time_v")
  check_frozen_state
}

for dataset in sift100k gist100k; do
  config="$SIFT_CONFIG"
  [[ "$dataset" != gist100k ]] || config="$GIST_CONFIG"
  for seed in "${SEEDS[@]}"; do
    for method in "${METHODS[@]}"; do
      run_child "$config" "$dataset" "$seed" "$method"
    done
  done
done
check_frozen_state

if [[ "${#FAILURES[@]}" -ne 0 ]]; then
  printf 'Dataset,RepeatSeed,Method,Failure\n' > "$STAGING/failures.csv"
  printf '%s\n' "${FAILURES[@]}" >> "$STAGING/failures.csv"
  printf '{"completion_status":"PARTIAL","failure_count":%s}\n' \
    "${#FAILURES[@]}" > "$STAGING/completion_status.json"
  mv "$STAGING" "$RESULT_ROOT"
  SUCCESS=1
  trap - EXIT
  echo "Phase 7 formal experiment partial: $RESULT_ROOT" >&2
  exit 2
fi

printf 'python3 %q --result-root %q\n' "$AGGREGATOR" "$STAGING" >> "$STAGING/commands.sh"
run_tool "$AGGREGATOR" --result-root "$STAGING"
printf 'python3 %q --result-root %q\n' "$PLOTTER" "$STAGING" >> "$STAGING/commands.sh"
run_tool "$PLOTTER" --result-root "$STAGING"
END_TIME_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 - "$STAGING/environment.json" "$STAGING/run_config.json" "$END_TIME_UTC" <<'PY'
import json, sys
for path in sys.argv[1:3]:
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    value["end_time_utc"] = sys.argv[3]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
PY
printf '{"completion_status":"SUCCESS","failure_count":0}\n' \
  > "$STAGING/completion_status.json"
mv "$STAGING" "$RESULT_ROOT"
SUCCESS=1
trap - EXIT
echo "Phase 7 multidataset formal experiment completed: $RESULT_ROOT"
