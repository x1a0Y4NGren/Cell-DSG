#!/usr/bin/env bash
set -euo pipefail

die() {
  echo "phase7 runner error: $*" >&2
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:?RESULT_ROOT is required}"
SIFT_CONFIG="${SIFT_CONFIG:?SIFT_CONFIG is required}"
GIST_CONFIG="${GIST_CONFIG:?GIST_CONFIG is required}"
THREAD_COUNT="${THREAD_COUNT:?THREAD_COUNT is required}"
CHILD_RUNNER="${PHASE7_CHILD_RUNNER:-$SCRIPT_DIR/run_phase61_online_dynamic.sh}"
AGGREGATOR="${PHASE7_AGGREGATOR:-$REPO_ROOT/analysis/phase7/aggregate_multidataset_pilot.py}"
PLOTTER="${PHASE7_PLOTTER:-$REPO_ROOT/analysis/phase7/plot_multidataset_pilot.py}"
RESOURCE_GATE="${PHASE7_RESOURCE_GATE:-$SCRIPT_DIR/check_phase61_resources.py}"
KNOWN_MAX_RSS_KIB="${KNOWN_MAX_RSS_KIB:-11725236}"
MIN_DISK_FREE_GIB="${MIN_DISK_FREE_GIB:-30}"

[[ "$THREAD_COUNT" =~ ^[1-9][0-9]*$ ]] || die "THREAD_COUNT must be a positive integer"
[[ ! -e "$RESULT_ROOT" ]] || die "RESULT_ROOT exists; refusing overwrite: $RESULT_ROOT"
for path in "$SIFT_CONFIG" "$GIST_CONFIG" "$CHILD_RUNNER" \
  "$AGGREGATOR" "$PLOTTER" "$RESOURCE_GATE"; do
  [[ -f "$path" ]] || die "missing required file: $path"
done

PARENT="$(dirname "$RESULT_ROOT")"
mkdir -p "$PARENT"

run_tool() {
  local tool="$1"
  shift
  if [[ "$tool" == *.py ]]; then
    python3 "$tool" "$@"
  else
    "$tool" "$@"
  fi
}

# The outer gate runs before a staging directory or either dataset child exists.
GATE_OUTPUT="$PARENT/.$(basename "$RESULT_ROOT").resource-preflight.json"
set +e
run_tool "$RESOURCE_GATE" \
  --known-peak-rss-kib "$KNOWN_MAX_RSS_KIB" \
  --safety-factor 1.5 \
  --disk-path "$PARENT" \
  --min-disk-free-gib "$MIN_DISK_FREE_GIB" \
  --output "$GATE_OUTPUT"
GATE_STATUS=$?
set -e
if [[ "$GATE_STATUS" -ne 0 ]]; then
  if [[ -f "$GATE_OUTPUT" ]]; then
    blocked="${RESULT_ROOT}.blocked-resource.$(date -u +%Y%m%dT%H%M%SZ).json"
    mv "$GATE_OUTPUT" "$blocked"
    echo "phase7 resource preflight preserved: $blocked" >&2
  fi
  die "resource gate blocked the pilot"
fi

STAGING="$(mktemp -d "$PARENT/.$(basename "$RESULT_ROOT").staging.XXXXXX")"
if [[ -f "$GATE_OUTPUT" ]]; then
  mv "$GATE_OUTPUT" "$STAGING/resource_preflight.json"
fi
SUCCESS=0
cleanup() {
  local status=$?
  if [[ "$SUCCESS" -eq 0 && -d "$STAGING" ]]; then
    local failed="${RESULT_ROOT}.failed.$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$STAGING" "$failed" || true
    echo "phase7 runner preserved failure artifacts: $failed" >&2
  fi
  exit "$status"
}
trap cleanup EXIT

mkdir -p "$STAGING/datasets"
START_TIME_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\n'
  printf 'THREAD_COUNT=%q RESULT_ROOT=%q SIFT_CONFIG=%q GIST_CONFIG=%q bash %q\n' \
    "$THREAD_COUNT" "$RESULT_ROOT" "$SIFT_CONFIG" "$GIST_CONFIG" "$0"
} > "$STAGING/commands.sh"

read_config_value() {
  local config="$1"
  local name="$2"
  (
    set -a
    # Configuration examples are trusted repository inputs or user-owned copies.
    source "$config"
    set +a
    printf '%s' "${!name-}"
  )
}

validate_config() {
  local config="$1"
  local expected_dataset="$2"
  local observed
  observed="$(read_config_value "$config" DATASET)"
  [[ "$observed" == "$expected_dataset" ]] ||
    die "$config DATASET must be $expected_dataset, observed $observed"
  observed="$(read_config_value "$config" RUN_METHODS)"
  [[ "$observed" == "cell hnsw primary winfilter-p1" ]] ||
    die "$config must select exactly the four approved methods"
  observed="$(read_config_value "$config" RANGE_REFERENCE_MODE)"
  [[ "$observed" == "generate" ]] || die "$config must use generated ranges"
  observed="$(read_config_value "$config" REPEAT_SEEDS)"
  [[ "$observed" == "2025" ]] || die "$config must use only repeat seed 2025"
  observed="$(read_config_value "$config" DATASET_MANIFEST)"
  [[ -f "$observed" ]] || die "missing dataset manifest from $config: $observed"
}

run_dataset() {
  local config="$1"
  local dataset="$2"
  local output="$3"
  validate_config "$config" "$dataset"
  {
    printf 'set -a; source %q; set +a; OMP_NUM_THREADS=%q RESULT_ROOT=%q bash %q\n' \
      "$config" "$THREAD_COUNT" "$output" "$CHILD_RUNNER"
  } >> "$STAGING/commands.sh"
  (
    set -a
    source "$config"
    set +a
    export RESULT_ROOT="$output"
    export THREAD_COUNT
    export OMP_NUM_THREADS="$THREAD_COUNT"
    bash "$CHILD_RUNNER"
  )
  [[ -f "$output/completion_status.json" ]] ||
    die "$dataset child did not publish completion_status.json"
  local manifest
  manifest="$(read_config_value "$config" DATASET_MANIFEST)"
  cp "$manifest" "$STAGING/datasets/${dataset}_manifest.json"
}

run_dataset "$SIFT_CONFIG" sift100k "$STAGING/sift100k"
run_dataset "$GIST_CONFIG" gist100k "$STAGING/gist100k"

SIFT_MANIFEST="$STAGING/datasets/sift100k_manifest.json"
GIST_MANIFEST="$STAGING/datasets/gist100k_manifest.json"
printf 'python3 %q --result-root %q --sift-manifest %q --gist-manifest %q\n' \
  "$AGGREGATOR" "$STAGING" "$SIFT_MANIFEST" "$GIST_MANIFEST" \
  >> "$STAGING/commands.sh"
run_tool "$AGGREGATOR" --result-root "$STAGING" \
  --sift-manifest "$SIFT_MANIFEST" --gist-manifest "$GIST_MANIFEST"
printf 'python3 %q --result-root %q\n' "$PLOTTER" "$STAGING" \
  >> "$STAGING/commands.sh"
run_tool "$PLOTTER" --result-root "$STAGING"

END_TIME_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
BUILD_DIR_VALUE="$(read_config_value "$SIFT_CONFIG" BUILD_DIR)"
python3 - "$STAGING/environment.json" "$REPO_ROOT" "$PARENT" \
  "$THREAD_COUNT" "$START_TIME_UTC" "$END_TIME_UTC" "$BUILD_DIR_VALUE" <<'PY'
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def output(command):
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def first_line(command):
    value = output(command)
    return value.splitlines()[0] if value else None


def lscpu_value(name):
    value = output(["lscpu"])
    if not value:
        return None
    for line in value.splitlines():
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


logical = os.cpu_count()
sockets = lscpu_value("Socket(s)")
cores_per_socket = lscpu_value("Core(s) per socket")
try:
    physical = int(sockets) * int(cores_per_socket)
except (TypeError, ValueError):
    physical = None
ram_bytes = None
try:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            ram_bytes = int(line.split()[1]) * 1024
            break
except (OSError, ValueError, IndexError):
    pass
filesystem = output(["df", "-T", sys.argv[3]])
git_commit = output(["git", "-C", sys.argv[2], "rev-parse", "HEAD"])
if not git_commit:
    windows_repo = output(["wslpath", "-w", sys.argv[2]])
    if windows_repo:
        git_commit = output(["git.exe", "-C", windows_repo, "rev-parse", "HEAD"])
build_type = None
cache = Path(sys.argv[7]) / "CMakeCache.txt"
try:
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("CMAKE_BUILD_TYPE:"):
            build_type = line.split("=", 1)[1]
            break
except OSError:
    pass
openmp_macro = output([
    "bash", "-c",
    "printf '' | c++ -fopenmp -dM -E -x c++ - 2>/dev/null | grep '^#define _OPENMP '",
])
payload = {
    "format_version": 1,
    "os": platform.platform(),
    "wsl_version": os.environ.get("WSL_DISTRO_NAME") or first_line(["uname", "-a"]),
    "kernel": platform.release(),
    "cpu": lscpu_value("Model name") or platform.processor(),
    "physical_cores": physical,
    "logical_cores": logical,
    "ram_bytes": ram_bytes,
    "compiler": first_line(["c++", "--version"]),
    "cmake": first_line(["cmake", "--version"]),
    "python": platform.python_version(),
    "openmp": {"macro": openmp_macro, "OMP_NUM_THREADS": sys.argv[4]},
    "git_commit": git_commit,
    "build_type": build_type,
    "thread_count": int(sys.argv[4]),
    "gnu_time": first_line(["/usr/bin/time", "--version"]),
    "filesystem": filesystem,
    "start_time_utc": sys.argv[5],
    "end_time_utc": sys.argv[6],
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

printf '{"completion_status":"SUCCESS"}\n' > "$STAGING/completion_status.json"
mv "$STAGING" "$RESULT_ROOT"
SUCCESS=1
echo "Phase 7 multidataset pilot completed: $RESULT_ROOT"
